fn barrierSquaredVal(s: f32, sHat: f32) -> f32 {
    if (s <= 0.0) { return 1e30; }
    if (s >= sHat) { return 0.0; }
    let u = s - sHat;
    return -(u * u * log(s / sHat)) / sHat;
}

fn barrierSquaredDeriv(s: f32, sHat: f32) -> f32 {
    if (s >= sHat) { return 0.0; }
    let ss = max(s, 1e-18);
    let u = ss - sHat;
    return (-2.0 * u * log(ss / sHat) - (u * u) / ss) / sHat;
}

fn barrierSquaredHess(s: f32, sHat: f32) -> f32 {
    if (s >= sHat) { return 0.0; }
    let ss = max(s, 1e-18);
    let u = ss - sHat;
    return (-2.0 * log(ss / sHat) - (4.0 * u) / ss + (u * u) / (ss * ss)) / sHat;
}
fn segmentIntersectsBox(a: vec3<f32>, b: vec3<f32>, shrink: f32) -> bool {
    let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
    let r = max(vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ) - vec3<f32>(shrink), vec3<f32>(0.0));
    let lo = c - r;
    let hi = c + r;
    let d = b - a;
    var tMin = 0.0;
    var tMax = 1.0;
    for (var k = 0u; k < 3u; k++) {
        let dk = d[k];
        let ak = a[k];
        if (abs(dk) < 1e-12) {
            if (ak < lo[k] || ak > hi[k]) { return false; }
        } else {
            let invD = 1.0 / dk;
            var t0 = (lo[k] - ak) * invD;
            var t1 = (hi[k] - ak) * invD;
            if (t0 > t1) { let tmp = t0; t0 = t1; t1 = tmp; }
            tMin = max(tMin, t0);
            tMax = min(tMax, t1);
            if (tMin > tMax) { return false; }
        }
    }
    return tMin <= tMax;
}

fn triIntersectsBoxSAT(v0: vec3<f32>, v1: vec3<f32>, v2: vec3<f32>, shrink: f32) -> bool {
    let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
    let r = max(vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ) - vec3<f32>(shrink), vec3<f32>(0.0));
    let a = v0 - c;
    let b = v1 - c;
    let d = v2 - c;
    let triLo = min(min(a, b), d);
    let triHi = max(max(a, b), d);
    if (any(triHi < -r) || any(triLo > r)) { return false; }

    let e0 = b - a;
    let e1 = d - b;
    let e2 = a - d;
    let triN = cross(e0, d - a);
    if (abs(dot(triN, a)) > dot(r, abs(triN))) { return false; }

    var edges = array<vec3<f32>, 3>(e0, e1, e2);
    var axes = array<vec3<f32>, 3>(
        vec3<f32>(1.0, 0.0, 0.0),
        vec3<f32>(0.0, 1.0, 0.0),
        vec3<f32>(0.0, 0.0, 1.0)
    );
    for (var i = 0u; i < 3u; i++) {
        for (var j = 0u; j < 3u; j++) {
            let ax = cross(edges[i], axes[j]);
            let p0 = dot(ax, a);
            let p1 = dot(ax, b);
            let p2 = dot(ax, d);
            let rBox = dot(r, abs(ax));
            if (max(p0, max(p1, p2)) < -rBox || min(p0, min(p1, p2)) > rBox) {
                return false;
            }
        }
    }
    return true;
}

fn cubeCornerPos(i: u32) -> vec3<f32> {
    let c = vec3<f32>(params.cubeCenterX, params.cubeCenterY, params.cubeCenterZ);
    let r = vec3<f32>(params.cubeHalfX, params.cubeHalfY, params.cubeHalfZ);
    return vec3<f32>(
        c.x + select(-r.x, r.x, (i & 1u) != 0u),
        c.y + select(-r.y, r.y, (i & 2u) != 0u),
        c.z + select(-r.z, r.z, (i & 4u) != 0u)
    );
}

fn cubeEdgeIndices(e: u32) -> vec2<u32> {
    switch (e) {
        case 0u:  { return vec2<u32>(0u, 1u); }
        case 1u:  { return vec2<u32>(2u, 3u); }
        case 2u:  { return vec2<u32>(4u, 5u); }
        case 3u:  { return vec2<u32>(6u, 7u); }
        case 4u:  { return vec2<u32>(0u, 2u); }
        case 5u:  { return vec2<u32>(1u, 3u); }
        case 6u:  { return vec2<u32>(4u, 6u); }
        case 7u:  { return vec2<u32>(5u, 7u); }
        case 8u:  { return vec2<u32>(0u, 4u); }
        case 9u:  { return vec2<u32>(1u, 5u); }
        case 10u: { return vec2<u32>(2u, 6u); }
        default:  { return vec2<u32>(3u, 7u); }
    }
}

struct EEDistInfo {
    distSq: f32,
    diff: vec3<f32>,
    u: f32,
    v: f32,
    uFree: bool,
    vFree: bool,
};

fn computeEEDistance(p1: vec3<f32>, q1: vec3<f32>, p2: vec3<f32>, q2: vec3<f32>) -> EEDistInfo {
    var info: EEDistInfo;
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r);
    let c = dot(d1, r);
    let b = dot(d1, d2);
    let denom = a * e - b * b;

    var s = 0.0;
    var t = 0.0;
    if (a <= 1e-18 && e <= 1e-18) {
        s = 0.0; t = 0.0;
    } else if (a <= 1e-18) {
        s = 0.0; t = clamp(f / e, 0.0, 1.0);
    } else if (e <= 1e-18) {
        t = 0.0; s = clamp(-c / a, 0.0, 1.0);
    } else {
        if (denom > 1e-14 * (a * e + 1.0)) {
            s = clamp((b * f - c * e) / denom, 0.0, 1.0);
        } else {
            s = 0.0;
        }
        t = (b * s + f) / e;
        if (t < 0.0) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else if (t > 1.0) {
            t = 1.0;
            s = clamp((b - c) / a, 0.0, 1.0);
        }
    }
    info.u = s;
    info.v = t;
    info.uFree = (s > 1e-6 && s < 1.0 - 1e-6);
    info.vFree = (t > 1e-6 && t < 1.0 - 1e-6);
    info.diff = (p1 + s * d1) - (p2 + t * d2);
    info.distSq = dot(info.diff, info.diff);
    return info;
}

struct PTDistInfo {
    distSq: f32,
    diff: vec3<f32>,
    bary: vec3<f32>,
    regionType: u32, // 0=vert, 1=edge, 2=face
    idxA: u32,
    idxB: u32,
};

fn computePTDistance(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> PTDistInfo {
    var info: PTDistInfo;
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;

    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        info.bary = vec3<f32>(1.0, 0.0, 0.0);
        info.diff = p - a;
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 0u; info.idxA = 0u; info.idxB = 1u;
        return info;
    }

    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        info.bary = vec3<f32>(0.0, 1.0, 0.0);
        info.diff = p - b;
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 0u; info.idxA = 1u; info.idxB = 1u;
        return info;
    }

    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let denom = d1 - d3;
        let t = select(0.0, d1 / denom, abs(denom) > 1e-18);
        info.bary = vec3<f32>(1.0 - t, t, 0.0);
        info.diff = p - (a + t * ab);
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 1u; info.idxA = 0u; info.idxB = 1u;
        return info;
    }

    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        info.bary = vec3<f32>(0.0, 0.0, 1.0);
        info.diff = p - c;
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 0u; info.idxA = 2u; info.idxB = 1u;
        return info;
    }

    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let denom = d2 - d6;
        let t = select(0.0, d2 / denom, abs(denom) > 1e-18);
        info.bary = vec3<f32>(1.0 - t, 0.0, t);
        info.diff = p - (a + t * ac);
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 1u; info.idxA = 0u; info.idxB = 2u;
        return info;
    }

    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let denom = (d4 - d3) + (d5 - d6);
        let t = select(0.0, (d4 - d3) / denom, abs(denom) > 1e-18);
        info.bary = vec3<f32>(0.0, 1.0 - t, t);
        info.diff = p - (b + t * (c - b));
        info.distSq = dot(info.diff, info.diff);
        info.regionType = 1u; info.idxA = 1u; info.idxB = 2u;
        return info;
    }

    let denom = va + vb + vc;
    let invD = select(0.0, 1.0 / denom, abs(denom) > 1e-18);
    let u = vb * invD;
    let v = vc * invD;
    info.bary = vec3<f32>(1.0 - u - v, u, v);
    info.diff = p - (a + u * ab + v * ac);
    info.distSq = dot(info.diff, info.diff);
    info.regionType = 2u; info.idxA = 0u; info.idxB = 1u;
    return info;
}

