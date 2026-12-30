/**
 * Deterministic CPU-side cloth mesh, rest-geometry, vertex-gather CSR adjacency,
 * and Progressive Dynamics prolongation builder matching cpp/cloth/ClothScenes.cpp
 * and cpp/cloth/ProgressiveHierarchy.cpp.
 */

export const SCENE_ID = {
  HangingCloth: 0,
  ClothTossFlat: 1,
  ClothTossCube: 2,
  ClothTwist: 3,
};

function cross3(ax, ay, az, bx, by, bz) {
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}

function dot3(ax, ay, az, bx, by, bz) {
  return ax * bx + ay * by + az * bz;
}

function norm3(x, y, z) {
  return Math.sqrt(x * x + y * y + z * z);
}

export function computeDihedralAngle(positions, i0, i1, i2, i3) {
  const x0 = positions[i0 * 3 + 0];
  const y0 = positions[i0 * 3 + 1];
  const z0 = positions[i0 * 3 + 2];
  const x1 = positions[i1 * 3 + 0];
  const y1 = positions[i1 * 3 + 1];
  const z1 = positions[i1 * 3 + 2];
  const x2 = positions[i2 * 3 + 0];
  const y2 = positions[i2 * 3 + 1];
  const z2 = positions[i2 * 3 + 2];
  const x3 = positions[i3 * 3 + 0];
  const y3 = positions[i3 * 3 + 1];
  const z3 = positions[i3 * 3 + 2];

  const n1 = cross3(x1 - x0, y1 - y0, z1 - z0, x2 - x0, y2 - y0, z2 - z0);
  const n2 = cross3(x2 - x3, y2 - y3, z2 - z3, x1 - x3, y1 - y3, z1 - z3);
  const n1Sq = dot3(n1[0], n1[1], n1[2], n1[0], n1[1], n1[2]);
  const n2Sq = dot3(n2[0], n2[1], n2[2], n2[0], n2[1], n2[2]);
  const denom = Math.sqrt(n1Sq * n2Sq);
  if (denom < 1e-24) return 0.0;

  const cosTheta = Math.max(-1.0, Math.min(1.0, dot3(n1[0], n1[1], n1[2], n2[0], n2[1], n2[2]) / denom));
  let angle = Math.acos(cosTheta);
  const cn = cross3(n2[0], n2[1], n2[2], n1[0], n1[1], n1[2]);
  if (dot3(cn[0], cn[1], cn[2], x1 - x2, y1 - y2, z1 - z2) < 0.0) {
    angle = -angle;
  }
  return angle;
}

export function makeClothGrid(nSeg) {
  const verts1D = nSeg + 1;
  const numVertices = verts1D * verts1D;
  const positions = new Float32Array(numVertices * 3);
  const step = 1.0 / nSeg;

  for (let j = 0; j <= nSeg; j++) {
    for (let i = 0; i <= nSeg; i++) {
      const idx = (j * verts1D + i) * 3;
      positions[idx + 0] = 0.5 - i * step;
      positions[idx + 1] = 0.0;
      positions[idx + 2] = 0.5 - j * step;
    }
  }

  const numFaces = nSeg * nSeg * 2;
  const faceIndices = new Uint32Array(numFaces * 3);
  let p = 0;
  for (let j = 0; j < nSeg; j++) {
    for (let i = 0; i < nSeg; i++) {
      const idx = j * verts1D + i;
      faceIndices[p++] = idx;
      faceIndices[p++] = idx + 1;
      faceIndices[p++] = idx + verts1D;

      faceIndices[p++] = idx + 1;
      faceIndices[p++] = idx + verts1D + 1;
      faceIndices[p++] = idx + verts1D;
    }
  }

  return { numVertices, numFaces, positions, faceIndices };
}

export function computeRestGeometry(state) {
  const { numVertices, numFaces, restPositions, faceIndices, density, thickness } = state;
  const nodalAreas = new Float64Array(numVertices);
  const nodalMasses = new Float32Array(numVertices);

  // Packed per-face float data: 8 floats per face (dmInv00, dmInv01, dmInv10, dmInv11, restArea, 0, 0, 0)
  const faceData = new Float32Array(numFaces * 8);
  const halfEdge = new Map();
  const edgeMap = new Map();
  const edges = [];
  const hinges = [];

  for (let fIdx = 0; fIdx < numFaces; fIdx++) {
    const v0 = faceIndices[fIdx * 3 + 0];
    const v1 = faceIndices[fIdx * 3 + 1];
    const v2 = faceIndices[fIdx * 3 + 2];

    const p0x = restPositions[v0 * 3 + 0];
    const p0y = restPositions[v0 * 3 + 1];
    const p0z = restPositions[v0 * 3 + 2];
    const e1x = restPositions[v1 * 3 + 0] - p0x;
    const e1y = restPositions[v1 * 3 + 1] - p0y;
    const e1z = restPositions[v1 * 3 + 2] - p0z;
    const e2x = restPositions[v2 * 3 + 0] - p0x;
    const e2y = restPositions[v2 * 3 + 1] - p0y;
    const e2z = restPositions[v2 * 3 + 2] - p0z;

    const n = cross3(e1x, e1y, e1z, e2x, e2y, e2z);
    const dblArea = norm3(n[0], n[1], n[2]);
    const restArea = 0.5 * dblArea;

    let dmInv00 = 1.0;
    let dmInv01 = 0.0;
    let dmInv10 = 0.0;
    let dmInv11 = 1.0;

    const e1Len = norm3(e1x, e1y, e1z);
    if (e1Len > 1e-12 && dblArea > 1e-12) {
      const t1x = e1x / e1Len;
      const t1y = e1y / e1Len;
      const t1z = e1z / e1Len;
      const nhx = n[0] / dblArea;
      const nhy = n[1] / dblArea;
      const nhz = n[2] / dblArea;
      const t2 = cross3(nhx, nhy, nhz, t1x, t1y, t1z);
      const dm00 = dot3(e1x, e1y, e1z, t1x, t1y, t1z);
      const dm01 = dot3(e2x, e2y, e2z, t1x, t1y, t1z);
      const dm10 = dot3(e1x, e1y, e1z, t2[0], t2[1], t2[2]);
      const dm11 = dot3(e2x, e2y, e2z, t2[0], t2[1], t2[2]);
      const det = dm00 * dm11 - dm01 * dm10;
      if (Math.abs(det) > 1e-12) {
        const invDet = 1.0 / det;
        dmInv00 = dm11 * invDet;
        dmInv01 = -dm01 * invDet;
        dmInv10 = -dm10 * invDet;
        dmInv11 = dm00 * invDet;
      }
    }

    const base = fIdx * 8;
    faceData[base + 0] = dmInv00;
    faceData[base + 1] = dmInv01;
    faceData[base + 2] = dmInv10;
    faceData[base + 3] = dmInv11;
    faceData[base + 4] = restArea;

    const thirdArea = restArea / 3.0;
    nodalAreas[v0] += thirdArea;
    nodalAreas[v1] += thirdArea;
    nodalAreas[v2] += thirdArea;

    const fv = [v0, v1, v2];
    for (let k = 0; k < 3; k++) {
      const a = fv[k];
      const b = fv[(k + 1) % 3];
      const opp = fv[(k + 2) % 3];

      const u = a < b ? a : b;
      const v = a < b ? b : a;
      const eKey = `${u}_${v}`;
      if (!edgeMap.has(eKey)) {
        edgeMap.set(eKey, edges.length);
        edges.push([u, v]);
      }

      const revKey = `${b}_${a}`;
      if (halfEdge.has(revKey)) {
        const oppOther = halfEdge.get(revKey);
        const X0x = restPositions[opp * 3 + 0];
        const X0y = restPositions[opp * 3 + 1];
        const X0z = restPositions[opp * 3 + 2];
        const X1x = restPositions[a * 3 + 0];
        const X1y = restPositions[a * 3 + 1];
        const X1z = restPositions[a * 3 + 2];
        const X2x = restPositions[b * 3 + 0];
        const X2y = restPositions[b * 3 + 1];
        const X2z = restPositions[b * 3 + 2];
        const X3x = restPositions[oppOther * 3 + 0];
        const X3y = restPositions[oppOther * 3 + 1];
        const X3z = restPositions[oppOther * 3 + 2];

        const n1 = cross3(X1x - X0x, X1y - X0y, X1z - X0z, X2x - X0x, X2y - X0y, X2z - X0z);
        const n2 = cross3(X2x - X3x, X2y - X3y, X2z - X3z, X1x - X3x, X1y - X3y, X1z - X3z);
        const lenEdge = norm3(X2x - X1x, X2y - X1y, X2z - X1z);
        const n1Norm = norm3(n1[0], n1[1], n1[2]);
        const n2Norm = norm3(n2[0], n2[1], n2[2]);
        if (lenEdge > 1e-12 && n1Norm > 1e-12 && n2Norm > 1e-12) {
          const restAngle = computeDihedralAngle(restPositions, opp, a, b, oppOther);
          const restH = (n1Norm + n2Norm) / (lenEdge * 6.0);
          hinges.push({
            v0: opp,
            v1: a,
            v2: b,
            v3: oppOther,
            restAngle,
            restEdgeLen: lenEdge,
            restH,
          });
        }
      } else {
        halfEdge.set(`${a}_${b}`, opp);
      }
    }
  }

  for (let i = 0; i < numVertices; i++) {
    nodalMasses[i] = density * thickness * nodalAreas[i];
  }

  // Sort edges canonically to match std::set ordering
  edges.sort((eA, eB) => (eA[0] !== eB[0] ? eA[0] - eB[0] : eA[1] - eB[1]));
  const numEdges = edges.length;
  const edgeIndices = new Uint32Array(numEdges * 2);
  for (let i = 0; i < numEdges; i++) {
    edgeIndices[i * 2 + 0] = edges[i][0];
    edgeIndices[i * 2 + 1] = edges[i][1];
  }

  const numHinges = hinges.length;
  const hingeVerts = new Uint32Array(numHinges * 4);
  const hingeData = new Float32Array(numHinges * 4); // (restAngle, restEdgeLen, restH, 0)
  for (let i = 0; i < numHinges; i++) {
    const h = hinges[i];
    hingeVerts[i * 4 + 0] = h.v0;
    hingeVerts[i * 4 + 1] = h.v1;
    hingeVerts[i * 4 + 2] = h.v2;
    hingeVerts[i * 4 + 3] = h.v3;
    hingeData[i * 4 + 0] = h.restAngle;
    hingeData[i * 4 + 1] = h.restEdgeLen;
    hingeData[i * 4 + 2] = h.restH;
    hingeData[i * 4 + 3] = 0.0;
  }

  // Build vertex-gather CSR lists for zero-atomic accumulation
  const triCounts = new Uint32Array(numVertices);
  for (let f = 0; f < numFaces; f++) {
    triCounts[faceIndices[f * 3 + 0]]++;
    triCounts[faceIndices[f * 3 + 1]]++;
    triCounts[faceIndices[f * 3 + 2]]++;
  }
  const vertTriOffsets = new Uint32Array(numVertices + 1);
  for (let i = 0; i < numVertices; i++) {
    vertTriOffsets[i + 1] = vertTriOffsets[i] + triCounts[i];
  }
  const vertTriItems = new Uint32Array(vertTriOffsets[numVertices] * 2);
  const triCursor = new Uint32Array(vertTriOffsets);
  for (let f = 0; f < numFaces; f++) {
    for (let s = 0; s < 3; s++) {
      const v = faceIndices[f * 3 + s];
      const pos = triCursor[v]++;
      vertTriItems[pos * 2 + 0] = f;
      vertTriItems[pos * 2 + 1] = s;
    }
  }

  const hingeCounts = new Uint32Array(numVertices);
  for (let h = 0; h < numHinges; h++) {
    for (let s = 0; s < 4; s++) {
      hingeCounts[hingeVerts[h * 4 + s]]++;
    }
  }
  const vertHingeOffsets = new Uint32Array(numVertices + 1);
  for (let i = 0; i < numVertices; i++) {
    vertHingeOffsets[i + 1] = vertHingeOffsets[i] + hingeCounts[i];
  }
  const vertHingeItems = new Uint32Array(vertHingeOffsets[numVertices] * 2);
  const hingeCursor = new Uint32Array(vertHingeOffsets);
  for (let h = 0; h < numHinges; h++) {
    for (let s = 0; s < 4; s++) {
      const v = hingeVerts[h * 4 + s];
      const pos = hingeCursor[v]++;
      vertHingeItems[pos * 2 + 0] = h;
      vertHingeItems[pos * 2 + 1] = s;
    }
  }

  const edgeCounts = new Uint32Array(numVertices);
  for (let e = 0; e < numEdges; e++) {
    edgeCounts[edgeIndices[e * 2 + 0]]++;
    edgeCounts[edgeIndices[e * 2 + 1]]++;
  }
  const vertEdgeOffsets = new Uint32Array(numVertices + 1);
  for (let i = 0; i < numVertices; i++) {
    vertEdgeOffsets[i + 1] = vertEdgeOffsets[i] + edgeCounts[i];
  }
  const vertEdgeItems = new Uint32Array(vertEdgeOffsets[numVertices] * 2);
  const edgeCursor = new Uint32Array(vertEdgeOffsets);
  for (let e = 0; e < numEdges; e++) {
    for (let s = 0; s < 2; s++) {
      const v = edgeIndices[e * 2 + s];
      const pos = edgeCursor[v]++;
      vertEdgeItems[pos * 2 + 0] = e;
      vertEdgeItems[pos * 2 + 1] = s;
    }
  }

  state.nodalMasses = nodalMasses;
  state.faceData = faceData;
  state.numEdges = numEdges;
  state.edgeIndices = edgeIndices;
  state.numHinges = numHinges;
  state.hingeVerts = hingeVerts;
  state.hingeData = hingeData;
  state.vertTriOffsets = vertTriOffsets;
  state.vertTriItems = vertTriItems;
  state.vertHingeOffsets = vertHingeOffsets;
  state.vertHingeItems = vertHingeItems;
  state.vertEdgeOffsets = vertEdgeOffsets;
  state.vertEdgeItems = vertEdgeItems;
}

export function updateHangingClothTargetAngle(state, angleDeg) {
  state.targetAngleDeg = angleDeg;
  if (state.sceneId !== SCENE_ID.HangingCloth || !state.restPositions) return;

  const nSeg = state.nSeg;
  const lastRowStart = nSeg * (nSeg + 1);
  const angle = (angleDeg * Math.PI) / 180.0;
  const topY = state.restPositions[1];
  const startZ = state.restPositions[2];
  const length = Math.abs(topY - state.restPositions[lastRowStart * 3 + 1]);
  const goalY = topY - length * Math.cos(angle);
  const goalZ = startZ + length * Math.sin(angle);

  const count = nSeg + 1;
  state.targetIndices = new Uint32Array(count);
  state.targetPositions = new Float32Array(count * 3);
  for (let i = 0; i <= nSeg; i++) {
    const idx = lastRowStart + i;
    state.targetIndices[i] = idx;
    state.targetPositions[i * 3 + 0] = state.restPositions[idx * 3 + 0];
    state.targetPositions[i * 3 + 1] = goalY;
    state.targetPositions[i * 3 + 2] = goalZ;
  }
}

export function packTwistDBCTargets4(state, t) {
  const nV = state.numVertices;
  const out = new Float32Array(nV * 4);
  const seg = state.nSeg;
  const verts1D = seg + 1;
  const centerY = state.twistCenterY ?? 0.35;
  const theta = Math.min(Math.max(0.0, state.twistRate ?? 1.5) * t, state.twistMaxAngle ?? Math.PI);
  const cosT = Math.cos(theta);
  const sinT = Math.sin(theta);

  for (let v = 0; v < nV; v++) {
    if (!state.dbcVertexMask[v]) continue;
    const i = v % verts1D;
    const sign = i === 0 ? 1.0 : -1.0;
    const rx = state.restPositions[v * 3 + 0];
    const ry0 = state.restPositions[v * 3 + 1] - centerY;
    const rz0 = state.restPositions[v * 3 + 2];
    const sa = sign * sinT;
    out[v * 4 + 0] = rx;
    out[v * 4 + 1] = centerY + ry0 * cosT - rz0 * sa;
    out[v * 4 + 2] = ry0 * sa + rz0 * cosT;
    out[v * 4 + 3] = 0.0;
  }
  return out;
}

export function applyCornerVelocities(nSeg, numVertices, vCorners) {
  const seg = Math.max(1, nSeg);
  const verts1D = seg + 1;
  const out = new Float32Array(numVertices * 3);
  for (let j = 0; j <= seg; j++) {
    const v = j / seg;
    for (let i = 0; i <= seg; i++) {
      const u = i / seg;
      const idx = (j * verts1D + i) * 3;
      const w0 = (1 - u) * (1 - v);
      const w1 = u * (1 - v);
      const w2 = (1 - u) * v;
      const w3 = u * v;
      out[idx + 0] = w0 * vCorners[0] + w1 * vCorners[3] + w2 * vCorners[6] + w3 * vCorners[9];
      out[idx + 1] = w0 * vCorners[1] + w1 * vCorners[4] + w2 * vCorners[7] + w3 * vCorners[10];
      out[idx + 2] = w0 * vCorners[2] + w1 * vCorners[5] + w2 * vCorners[8] + w3 * vCorners[11];
    }
  }
  return out;
}

export function buildClothScene(sceneId, nSeg) {
  const seg = Math.max(2, nSeg | 0);
  const grid = makeClothGrid(seg);
  const { numVertices, numFaces, positions: restPositions, faceIndices } = grid;

  const state = {
    sceneId,
    nSeg: seg,
    numVertices,
    numFaces,
    faceIndices,
    restPositions,
    positions: new Float32Array(restPositions),
    initVelocities: new Float32Array(numVertices * 3),
    initialVelocity: [0, 0, 0],
    density: 4.72e3,
    thickness: 3.18e-2,
    membraneStretch: 5e5,
    membraneCompress: 5e3,
    bendingStiffness: 2e2,
    gravityY: -9.81,
    windType: 0,
    windDir: [0, 0, 0],
    windOmega: 2.0,
    windPhi: 0.0,
    dt: 0.02,
    newtonTol: 1e-3,
    maxNewtonIters: 50,
    pcgTol: 1e-6,
    maxPcgIters: 500,
    hasFloor: false,
    floorY: -0.5,
    dHat: 0.008,
    selfDHat: 0.004,
    kappa: 2e5,
    muFriction: 0.35,
    epsVFriction: 0.02,
    enableSelfCollision: false,
    cube: {
      enabled: false,
      center: [0.0, -0.25, 0.15],
      halfExtents: [0.25, 0.25, 0.25],
    },
    pinnedIndices: new Uint32Array(0),
    dbcVertexMask: new Uint32Array(numVertices),
    dbcTargets: new Float32Array(numVertices * 3),
    targetIndices: new Uint32Array(0),
    targetPositions: new Float32Array(0),
    targetAngleDeg: 40.0,
    twistRate: 1.5,
    twistMaxAngle: Math.PI,
    twistCenterY: 0.35,
  };

  if (sceneId === SCENE_ID.HangingCloth) {
    for (let i = 0; i < numVertices; i++) {
      restPositions[i * 3 + 1] = restPositions[i * 3 + 2] + 0.5;
      restPositions[i * 3 + 2] = 0.0;
    }
    state.positions.set(restPositions);
    state.windType = 1;
    state.windDir = [0.0, 1.0, 5.0];
    computeRestGeometry(state);

    const pinnedCount = seg + 1;
    state.pinnedIndices = new Uint32Array(pinnedCount);
    for (let i = 0; i <= seg; i++) {
      state.pinnedIndices[i] = i;
      state.dbcVertexMask[i] = 1;
      state.dbcTargets[i * 3 + 0] = restPositions[i * 3 + 0];
      state.dbcTargets[i * 3 + 1] = restPositions[i * 3 + 1];
      state.dbcTargets[i * 3 + 2] = restPositions[i * 3 + 2];
    }
    updateHangingClothTargetAngle(state, 40.0);
  } else if (sceneId === SCENE_ID.ClothTwist) {
    for (let i = 0; i < numVertices; i++) {
      restPositions[i * 3 + 1] += state.twistCenterY;
    }
    state.positions.set(restPositions);
    state.windType = 0;
    state.windDir = [0.0, 0.0, 0.0];
    state.hasFloor = false;
    state.cube.enabled = false;
    state.enableSelfCollision = true;
    state.selfDHat = 0.006;
    state.muFriction = 0.2;
    computeRestGeometry(state);

    const verts1D = seg + 1;
    const pinnedCount = verts1D * 2;
    state.pinnedIndices = new Uint32Array(pinnedCount);
    for (let j = 0; j <= seg; j++) {
      const rightIdx = j * verts1D;
      const leftIdx = j * verts1D + seg;
      state.pinnedIndices[j * 2 + 0] = rightIdx;
      state.pinnedIndices[j * 2 + 1] = leftIdx;

      state.dbcVertexMask[rightIdx] = 1;
      state.dbcTargets[rightIdx * 3 + 0] = restPositions[rightIdx * 3 + 0];
      state.dbcTargets[rightIdx * 3 + 1] = restPositions[rightIdx * 3 + 1];
      state.dbcTargets[rightIdx * 3 + 2] = restPositions[rightIdx * 3 + 2];

      state.dbcVertexMask[leftIdx] = 1;
      state.dbcTargets[leftIdx * 3 + 0] = restPositions[leftIdx * 3 + 0];
      state.dbcTargets[leftIdx * 3 + 1] = restPositions[leftIdx * 3 + 1];
      state.dbcTargets[leftIdx * 3 + 2] = restPositions[leftIdx * 3 + 2];
    }

    const previewTheta = state.twistRate * 1.2;
    const cosT = Math.cos(previewTheta);
    const sinT = Math.sin(previewTheta);
    state.targetIndices = new Uint32Array(pinnedCount);
    state.targetPositions = new Float32Array(pinnedCount * 3);
    for (let j = 0; j <= seg; j++) {
      const rightIdx = j * verts1D;
      const leftIdx = j * verts1D + seg;
      const rz0 = restPositions[rightIdx * 3 + 2];
      state.targetIndices[j * 2 + 0] = rightIdx;
      state.targetPositions[j * 6 + 0] = restPositions[rightIdx * 3 + 0];
      state.targetPositions[j * 6 + 1] = state.twistCenterY - rz0 * sinT;
      state.targetPositions[j * 6 + 2] = rz0 * cosT;

      const lz0 = restPositions[leftIdx * 3 + 2];
      state.targetIndices[j * 2 + 1] = leftIdx;
      state.targetPositions[j * 6 + 3] = restPositions[leftIdx * 3 + 0];
      state.targetPositions[j * 6 + 4] = state.twistCenterY + lz0 * sinT;
      state.targetPositions[j * 6 + 5] = lz0 * cosT;
    }
  } else {
    const isCube = sceneId === SCENE_ID.ClothTossCube;
    const offY = isCube ? 0.45 : 0.35;
    const offZ = isCube ? -0.60 : -0.70;
    const initVel = isCube ? [0.0, 0.6, 1.55] : [0.0, 0.8, 1.8];
    for (let i = 0; i < numVertices; i++) {
      restPositions[i * 3 + 1] += offY;
      restPositions[i * 3 + 2] += offZ;
      state.initVelocities[i * 3 + 0] = initVel[0];
      state.initVelocities[i * 3 + 1] = initVel[1];
      state.initVelocities[i * 3 + 2] = initVel[2];
    }
    state.positions.set(restPositions);
    state.initialVelocity = initVel;
    state.hasFloor = true;
    state.enableSelfCollision = true;
    computeRestGeometry(state);

    if (!isCube) {
      const targetY = state.floorY + 0.005;
      const targetOffsetZ = 1.15;
      const count = (seg + 1) * 2;
      state.targetIndices = new Uint32Array(count);
      state.targetPositions = new Float32Array(count * 3);
      for (let i = 0; i <= seg; i++) {
        const topIdx = i;
        const botIdx = seg * (seg + 1) + i;
        state.targetIndices[i * 2 + 0] = topIdx;
        state.targetPositions[i * 6 + 0] = restPositions[topIdx * 3 + 0];
        state.targetPositions[i * 6 + 1] = targetY;
        state.targetPositions[i * 6 + 2] = restPositions[topIdx * 3 + 2] + targetOffsetZ;

        state.targetIndices[i * 2 + 1] = botIdx;
        state.targetPositions[i * 6 + 3] = restPositions[botIdx * 3 + 0];
        state.targetPositions[i * 6 + 4] = targetY;
        state.targetPositions[i * 6 + 5] = restPositions[botIdx * 3 + 2] + targetOffsetZ;
      }
    } else {
      state.cube.enabled = true;
      const topY = state.cube.center[1] + state.cube.halfExtents[1] + 0.005;
      const mid = Math.floor(seg / 2);
      const centerIdx = mid * (seg + 1) + mid;
      state.targetIndices = new Uint32Array([centerIdx]);
      state.targetPositions = new Float32Array([state.cube.center[0], topY, state.cube.center[2]]);
    }
  }

  return state;
}

export function maxSupportedLevels(nSeg) {
  let levels = 0;
  let seg = nSeg;
  while (seg >= 4 && seg % 2 === 0) {
    seg = seg / 2;
    levels++;
  }
  return levels;
}

/**
 * Builds both forward gather (4 parents per fine vertex) and transpose gather CSR
 * (contributing fine vertices per coarse vertex) for zero-atomic GPU prolongation & restriction.
 */
export function buildBilinearGridProlongation(segsCoarse, segsFine) {
  const numCoarseNodes = (segsCoarse + 1) * (segsCoarse + 1);
  const numFineNodes = (segsFine + 1) * (segsFine + 1);

  const fineParentIndices = new Uint32Array(numFineNodes * 4);
  const fineParentWeights = new Float32Array(numFineNodes * 4);
  const coarseLists = Array.from({ length: numCoarseNodes }, () => []);

  const stride = Math.floor(segsFine / segsCoarse);
  const coarseVerts1D = segsCoarse + 1;

  for (let J = 0; J <= segsFine; J++) {
    for (let I = 0; I <= segsFine; I++) {
      const fine = J * (segsFine + 1) + I;
      const ci = Math.floor(I / stride);
      const cj = Math.floor(J / stride);
      const ri = I % stride;
      const rj = J % stride;
      const u = ri / stride;
      const v = rj / stride;

      const entries = [];
      if (ri === 0 && rj === 0) {
        entries.push([cj * coarseVerts1D + ci, 1.0]);
      } else if (ri === 0) {
        entries.push([cj * coarseVerts1D + ci, 1.0 - v]);
        entries.push([(cj + 1) * coarseVerts1D + ci, v]);
      } else if (rj === 0) {
        entries.push([cj * coarseVerts1D + ci, 1.0 - u]);
        entries.push([cj * coarseVerts1D + (ci + 1), u]);
      } else {
        entries.push([cj * coarseVerts1D + ci, (1.0 - u) * (1.0 - v)]);
        entries.push([cj * coarseVerts1D + (ci + 1), u * (1.0 - v)]);
        entries.push([(cj + 1) * coarseVerts1D + ci, (1.0 - u) * v]);
        entries.push([(cj + 1) * coarseVerts1D + (ci + 1), u * v]);
      }

      for (let k = 0; k < 4; k++) {
        if (k < entries.length) {
          fineParentIndices[fine * 4 + k] = entries[k][0];
          fineParentWeights[fine * 4 + k] = entries[k][1];
          coarseLists[entries[k][0]].push([fine, entries[k][1]]);
        } else {
          fineParentIndices[fine * 4 + k] = 0;
          fineParentWeights[fine * 4 + k] = 0.0;
        }
      }
    }
  }

  const coarseChildOffsets = new Uint32Array(numCoarseNodes + 1);
  for (let c = 0; c < numCoarseNodes; c++) {
    coarseChildOffsets[c + 1] = coarseChildOffsets[c] + coarseLists[c].length;
  }
  const totalEntries = coarseChildOffsets[numCoarseNodes];
  const coarseChildIndices = new Uint32Array(totalEntries);
  const coarseChildWeights = new Float32Array(totalEntries);
  let ptr = 0;
  for (let c = 0; c < numCoarseNodes; c++) {
    for (const [fIdx, w] of coarseLists[c]) {
      coarseChildIndices[ptr] = fIdx;
      coarseChildWeights[ptr] = w;
      ptr++;
    }
  }

  return {
    numCoarseNodes,
    numFineNodes,
    fineParentIndices,
    fineParentWeights,
    coarseChildOffsets,
    coarseChildIndices,
    coarseChildWeights,
  };
}

export function buildProgressiveHierarchy(finestState, requestedLevels) {
  const maxL = maxSupportedLevels(finestState.nSeg);
  const L = Math.max(0, Math.min(requestedLevels | 0, maxL));
  const levels = [];

  for (let l = 0; l <= L; l++) {
    const coarsenShift = L - l;
    const seg = finestState.nSeg >> coarsenShift;
    const state = l === L ? finestState : buildClothScene(finestState.sceneId, seg);
    const pToFinest = buildBilinearGridProlongation(seg, finestState.nSeg);
    levels.push({
      level: l,
      nSeg: seg,
      state,
      pToFinest,
      pToNextFiner: null,
    });
  }

  for (let l = 0; l < L; l++) {
    levels[l].pToNextFiner = buildBilinearGridProlongation(levels[l].nSeg, levels[l + 1].nSeg);
  }

  return { finestLevel: L, levels };
}
