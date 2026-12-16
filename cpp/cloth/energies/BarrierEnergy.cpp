#include "BarrierEnergy.h"
#include "../MathHelpers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>

namespace cloth {

namespace {

inline double barrierLinearVal(double d, double dHat) {
    if (d <= 0.0) return std::numeric_limits<double>::infinity();
    if (d >= dHat) return 0.0;
    const double u = d - dHat;
    return -u * u * std::log(d / dHat);
}

inline double barrierLinearDeriv(double d, double dHat) {
    if (d >= dHat) return 0.0;
    const double dd = std::max(d, 1e-12);
    const double u = dd - dHat;
    return -2.0 * u * std::log(dd / dHat) - (u * u) / dd;
}

inline double barrierLinearHess(double d, double dHat) {
    if (d >= dHat) return 0.0;
    const double dd = std::max(d, 1e-12);
    const double u = dd - dHat;
    return -2.0 * std::log(dd / dHat) - (4.0 * u) / dd + (u * u) / (dd * dd);
}

// Squared-distance IPC barrier normalized by 1/sHat so energy & force scale match linear barrier.
inline double barrierSquaredVal(double s, double sHat) {
    if (s <= 0.0) return std::numeric_limits<double>::infinity();
    if (s >= sHat) return 0.0;
    const double u = s - sHat;
    return -(u * u * std::log(s / sHat)) / sHat;
}

inline double barrierSquaredDeriv(double s, double sHat) {
    if (s >= sHat) return 0.0;
    const double ss = std::max(s, 1e-24);
    const double u = ss - sHat;
    return (-2.0 * u * std::log(ss / sHat) - (u * u) / ss) / sHat;
}

inline double barrierSquaredHess(double s, double sHat) {
    if (s >= sHat) return 0.0;
    const double ss = std::max(s, 1e-24);
    const double u = ss - sHat;
    return (-2.0 * std::log(ss / sHat) - (4.0 * u) / ss + (u * u) / (ss * ss)) / sHat;
}

struct BoxDistResult {
    double dist = 0.0;
    Vec3 normal{0.0, 0.0, 0.0};
    double activeMask[3] = {0.0, 0.0, 0.0};
};

// Exact Euclidean distance from point `x` to AABB `[c - r, c + r]` when outside.
// Returns `dist <= 0` if `x` is inside or on the boundary.
inline BoxDistResult evalBoxDistance(const Vec3& x, const CubeCollider& cube) {
    BoxDistResult res;
    const Vec3 delta = x - cube.center;
    double w[3] = {0.0, 0.0, 0.0};
    double sgn[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3; ++k) {
        double q = std::abs(delta[k]) - cube.halfExtents[k];
        if (q > 0.0) {
            w[k] = q;
            sgn[k] = (delta[k] >= 0.0) ? 1.0 : -1.0;
            res.activeMask[k] = 1.0;
        }
    }
    const double dSq = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if (dSq <= 0.0) {
        res.dist = 0.0;
        return res;
    }
    res.dist = std::sqrt(dSq);
    for (int k = 0; k < 3; ++k) {
        res.normal[k] = sgn[k] * (w[k] / res.dist);
    }
    return res;
}

inline void buildCubeCornersAndEdges(const CubeCollider& cube,
                                     std::array<Vec3, 8>& corners,
                                     std::array<std::pair<int, int>, 12>& edges) {
    const Vec3& c = cube.center;
    const Vec3& r = cube.halfExtents;
    for (int i = 0; i < 8; ++i) {
        corners[i] = Vec3{
            c.x + ((i & 1) ? r.x : -r.x),
            c.y + ((i & 2) ? r.y : -r.y),
            c.z + ((i & 4) ? r.z : -r.z)
        };
    }
    edges = {{
        {0, 1}, {2, 3}, {4, 5}, {6, 7}, // X edges
        {0, 2}, {1, 3}, {4, 6}, {5, 7}, // Y edges
        {0, 4}, {1, 5}, {2, 6}, {3, 7}  // Z edges
    }};
}

// ---------------------------------------------------------------------------
// Point-Triangle squared distance + closed-form Schur-complement Hessian
// Nodes: q = [p, t0, t1, t2] (4 nodes = 12 DOFs).
// ---------------------------------------------------------------------------
struct PTDistanceInfo {
    double distSq = 0.0;
    Vec3 diff{0.0, 0.0, 0.0}; // p - closest
    double bary[3] = {0.0, 0.0, 0.0};
    int regionType = 0; // 0 = vertex, 1 = edge, 2 = face
    int idxA = 0;       // vertex idx in {0,1,2}, or edge start in {0,1,2}
    int idxB = 1;       // edge end in {0,1,2}
    double u = 0.0;
    double v = 0.0;
};

PTDistanceInfo computePTDistance(const Vec3& p, const Vec3& a, const Vec3& b, const Vec3& c) {
    PTDistanceInfo info;
    const Vec3 ab = b - a;
    const Vec3 ac = c - a;
    const Vec3 ap = p - a;

    const double d1 = dot(ab, ap);
    const double d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        info.bary[0] = 1.0;
        info.diff = p - a;
        info.distSq = info.diff.normSq();
        info.regionType = 0;
        info.idxA = 0;
        return info;
    }

    const Vec3 bp = p - b;
    const double d3 = dot(ab, bp);
    const double d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        info.bary[1] = 1.0;
        info.diff = p - b;
        info.distSq = info.diff.normSq();
        info.regionType = 0;
        info.idxA = 1;
        return info;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double denom = d1 - d3;
        const double t = (std::abs(denom) > 1e-24) ? (d1 / denom) : 0.0;
        info.bary[0] = 1.0 - t;
        info.bary[1] = t;
        info.diff = p - (a + t * ab);
        info.distSq = info.diff.normSq();
        info.regionType = 1;
        info.idxA = 0;
        info.idxB = 1;
        info.u = t;
        return info;
    }

    const Vec3 cp = p - c;
    const double d5 = dot(ab, cp);
    const double d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        info.bary[2] = 1.0;
        info.diff = p - c;
        info.distSq = info.diff.normSq();
        info.regionType = 0;
        info.idxA = 2;
        return info;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double denom = d2 - d6;
        const double t = (std::abs(denom) > 1e-24) ? (d2 / denom) : 0.0;
        info.bary[0] = 1.0 - t;
        info.bary[2] = t;
        info.diff = p - (a + t * ac);
        info.distSq = info.diff.normSq();
        info.regionType = 1;
        info.idxA = 0;
        info.idxB = 2;
        info.u = t;
        return info;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double t = (std::abs(denom) > 1e-24) ? ((d4 - d3) / denom) : 0.0;
        info.bary[1] = 1.0 - t;
        info.bary[2] = t;
        info.diff = p - (b + t * (c - b));
        info.distSq = info.diff.normSq();
        info.regionType = 1;
        info.idxA = 1;
        info.idxB = 2;
        info.u = t;
        return info;
    }

    const double denom = va + vb + vc;
    const double invD = (std::abs(denom) > 1e-24) ? (1.0 / denom) : 0.0;
    const double u = vb * invD;
    const double v = vc * invD;
    info.bary[0] = 1.0 - u - v;
    info.bary[1] = u;
    info.bary[2] = v;
    info.diff = p - (a + u * ab + v * ac);
    info.distSq = info.diff.normSq();
    info.regionType = 2;
    info.u = u;
    info.v = v;
    return info;
}

void evalPTGradAndHess(const Vec3 q[4], const PTDistanceInfo& info,
                       Vec3 gradS[4], double hessS12[144]) {
    const double c[4] = {1.0, -info.bary[0], -info.bary[1], -info.bary[2]};
    for (int i = 0; i < 4; ++i) {
        gradS[i] = (2.0 * c[i]) * info.diff;
    }

    for (int i = 0; i < 144; ++i) hessS12[i] = 0.0;
    auto addBlock3 = [&](int ni, int nj, const Mat3& M) {
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                hessS12[(ni * 3 + r) * 12 + (nj * 3 + col)] += M.m[r][col];
            }
        }
    };

    for (int i = 0; i < 4; ++i) {
        if (c[i] == 0.0) continue;
        for (int j = 0; j < 4; ++j) {
            if (c[j] == 0.0) continue;
            addBlock3(i, j, Mat3::identity() * (2.0 * c[i] * c[j]));
        }
    }

    if (info.regionType == 1) {
        const int nA = 1 + info.idxA;
        const int nB = 1 + info.idxB;
        const Vec3 e = q[nB] - q[nA];
        const double fuu = 2.0 * e.normSq();
        if (fuu > 1e-20) {
            Vec3 fqu[4];
            double dcdu[4] = {0.0, 0.0, 0.0, 0.0};
            dcdu[nA] = 1.0;
            dcdu[nB] = -1.0;
            for (int i = 0; i < 4; ++i) {
                fqu[i] = (2.0 * dcdu[i]) * info.diff - (2.0 * c[i]) * e;
            }
            const double invFuu = 1.0 / fuu;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    addBlock3(i, j, Mat3::outer(fqu[i], fqu[j]) * (-invFuu));
                }
            }
        }
    } else if (info.regionType == 2) {
        const Vec3 e1 = q[2] - q[1];
        const Vec3 e2 = q[3] - q[1];
        const double g00 = 2.0 * dot(e1, e1);
        const double g01 = 2.0 * dot(e1, e2);
        const double g11 = 2.0 * dot(e2, e2);
        const double det = g00 * g11 - g01 * g01;
        if (std::abs(det) > 1e-24) {
            const double invDet = 1.0 / det;
            const double invG[2][2] = {
                { g11 * invDet, -g01 * invDet},
                {-g01 * invDet,  g00 * invDet}
            };
            const double dcdu[4] = {0.0, 1.0, -1.0, 0.0};
            const double dcdv[4] = {0.0, 1.0, 0.0, -1.0};
            Vec3 fqu[4], fqv[4];
            for (int i = 0; i < 4; ++i) {
                fqu[i] = (2.0 * dcdu[i]) * info.diff - (2.0 * c[i]) * e1;
                fqv[i] = (2.0 * dcdv[i]) * info.diff - (2.0 * c[i]) * e2;
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    Mat3 sub = Mat3::outer(fqu[i], fqu[j]) * invG[0][0]
                             + Mat3::outer(fqu[i], fqv[j]) * invG[0][1]
                             + Mat3::outer(fqv[i], fqu[j]) * invG[1][0]
                             + Mat3::outer(fqv[i], fqv[j]) * invG[1][1];
                    addBlock3(i, j, sub * -1.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Edge-Edge squared distance + closed-form Schur-complement Hessian
// Nodes: q = [a0, a1, b0, b1] (4 nodes = 12 DOFs).
// ---------------------------------------------------------------------------
struct EEDistanceInfo {
    double distSq = 0.0;
    Vec3 diff{0.0, 0.0, 0.0}; // A(u) - B(v)
    double u = 0.0;
    double v = 0.0;
    bool uFree = false;
    bool vFree = false;
};

EEDistanceInfo computeEEDistance(const Vec3& p1, const Vec3& q1,
                                 const Vec3& p2, const Vec3& q2) {
    EEDistanceInfo info;
    const Vec3 d1 = q1 - p1;
    const Vec3 d2 = q2 - p2;
    const Vec3 r = p1 - p2;
    const double a = dot(d1, d1);
    const double e = dot(d2, d2);
    const double f = dot(d2, r);
    const double c = dot(d1, r);
    const double b = dot(d1, d2);
    const double denom = a * e - b * b;

    double s = 0.0;
    double t = 0.0;

    if (a <= 1e-24 && e <= 1e-24) {
        s = 0.0;
        t = 0.0;
    } else if (a <= 1e-24) {
        s = 0.0;
        t = std::clamp(f / e, 0.0, 1.0);
    } else if (e <= 1e-24) {
        t = 0.0;
        s = std::clamp(-c / a, 0.0, 1.0);
    } else {
        if (denom > 1e-20 * (a * e + 1.0)) {
            s = std::clamp((b * f - c * e) / denom, 0.0, 1.0);
        } else {
            s = 0.0;
        }
        t = (b * s + f) / e;
        if (t < 0.0) {
            t = 0.0;
            s = std::clamp(-c / a, 0.0, 1.0);
        } else if (t > 1.0) {
            t = 1.0;
            s = std::clamp((b - c) / a, 0.0, 1.0);
        }
    }

    info.u = s;
    info.v = t;
    info.uFree = (s > 1e-12 && s < 1.0 - 1e-12);
    info.vFree = (t > 1e-12 && t < 1.0 - 1e-12);
    info.diff = (p1 + s * d1) - (p2 + t * d2);
    info.distSq = info.diff.normSq();
    return info;
}

void evalEEGradAndHess(const Vec3 q[4], const EEDistanceInfo& info,
                       Vec3 gradS[4], double hessS12[144]) {
    const double c[4] = {1.0 - info.u, info.u, -(1.0 - info.v), -info.v};
    for (int i = 0; i < 4; ++i) {
        gradS[i] = (2.0 * c[i]) * info.diff;
    }

    for (int i = 0; i < 144; ++i) hessS12[i] = 0.0;
    auto addBlock3 = [&](int ni, int nj, const Mat3& M) {
        for (int r = 0; r < 3; ++r) {
            for (int col = 0; col < 3; ++col) {
                hessS12[(ni * 3 + r) * 12 + (nj * 3 + col)] += M.m[r][col];
            }
        }
    };

    for (int i = 0; i < 4; ++i) {
        if (c[i] == 0.0) continue;
        for (int j = 0; j < 4; ++j) {
            if (c[j] == 0.0) continue;
            addBlock3(i, j, Mat3::identity() * (2.0 * c[i] * c[j]));
        }
    }

    const Vec3 ea = q[1] - q[0];
    const Vec3 eb = q[3] - q[2];
    const double dcdu[4] = {-1.0, 1.0, 0.0, 0.0};
    const double dcdv[4] = {0.0, 0.0, 1.0, -1.0};

    if (info.uFree && info.vFree) {
        const double g00 = 2.0 * dot(ea, ea);
        const double g01 = -2.0 * dot(ea, eb);
        const double g11 = 2.0 * dot(eb, eb);
        const double det = g00 * g11 - g01 * g01;
        if (det > 1e-18 * (g00 * g11 + 1e-24)) {
            const double invDet = 1.0 / det;
            const double invG[2][2] = {
                { g11 * invDet, -g01 * invDet},
                {-g01 * invDet,  g00 * invDet}
            };
            Vec3 fqu[4], fqv[4];
            for (int i = 0; i < 4; ++i) {
                fqu[i] = (2.0 * dcdu[i]) * info.diff + (2.0 * c[i]) * ea;
                fqv[i] = (2.0 * dcdv[i]) * info.diff - (2.0 * c[i]) * eb;
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    Mat3 sub = Mat3::outer(fqu[i], fqu[j]) * invG[0][0]
                             + Mat3::outer(fqu[i], fqv[j]) * invG[0][1]
                             + Mat3::outer(fqv[i], fqu[j]) * invG[1][0]
                             + Mat3::outer(fqv[i], fqv[j]) * invG[1][1];
                    addBlock3(i, j, sub * -1.0);
                }
            }
        } else if (g00 > 1e-20) {
            // Nearly parallel edges: drop rank-deficient mode by keeping 1D Schur along ea.
            const double invFuu = 1.0 / g00;
            Vec3 fqu[4];
            for (int i = 0; i < 4; ++i) {
                fqu[i] = (2.0 * dcdu[i]) * info.diff + (2.0 * c[i]) * ea;
            }
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    addBlock3(i, j, Mat3::outer(fqu[i], fqu[j]) * (-invFuu));
                }
            }
        }
    } else if (info.uFree) {
        const double fuu = 2.0 * dot(ea, ea);
        if (fuu > 1e-20) {
            Vec3 fqu[4];
            for (int i = 0; i < 4; ++i) {
                fqu[i] = (2.0 * dcdu[i]) * info.diff + (2.0 * c[i]) * ea;
            }
            const double invFuu = 1.0 / fuu;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    addBlock3(i, j, Mat3::outer(fqu[i], fqu[j]) * (-invFuu));
                }
            }
        }
    } else if (info.vFree) {
        const double fvv = 2.0 * dot(eb, eb);
        if (fvv > 1e-20) {
            Vec3 fqv[4];
            for (int i = 0; i < 4; ++i) {
                fqv[i] = (2.0 * dcdv[i]) * info.diff - (2.0 * c[i]) * eb;
            }
            const double invFvv = 1.0 / fvv;
            for (int i = 0; i < 4; ++i) {
                for (int j = 0; j < 4; ++j) {
                    addBlock3(i, j, Mat3::outer(fqv[i], fqv[j]) * (-invFvv));
                }
            }
        }
    }
}

inline Mat3 skewMat(const Vec3& w) {
    Mat3 S;
    S.m[0][1] = -w.z; S.m[0][2] =  w.y;
    S.m[1][0] =  w.z; S.m[1][2] = -w.x;
    S.m[2][0] = -w.y; S.m[2][1] =  w.x;
    return S;
}

// IPC smooth C1 edge-edge cross-product mollifier m(||ea x eb||^2 / cBar).
struct EEMollifier {
    double m = 1.0;
    double mc = 0.0;
    double mcc = 0.0;
    Vec3 gradC[4];
    double hessC12[144] = {};
    bool active = false; // true if c < cBar
};

EEMollifier evalEEMollifier(const Vec3 q[4], double cBar, bool needHess) {
    EEMollifier out;
    if (cBar <= 1e-24) return out;
    const Vec3 ea = q[1] - q[0];
    const Vec3 eb = q[3] - q[2];
    const Vec3 v = cross(ea, eb);
    const double c = v.normSq();
    if (c >= cBar) return out;

    out.active = true;
    const double t = c / cBar;
    out.m = -t * t + 2.0 * t;
    out.mc = 2.0 * (1.0 - t) / cBar;
    out.mcc = -2.0 / (cBar * cBar);

    const Mat3 Sb = skewMat(eb);
    const Mat3 Sa = skewMat(ea);
    const Mat3 J[4] = { Sb, Sb * -1.0, Sa * -1.0, Sa };
    for (int i = 0; i < 4; ++i) {
        out.gradC[i] = (J[i].transpose() * v) * 2.0;
    }

    if (needHess) {
        const Mat3 Sv = skewMat(v);
        const double ca[4] = {-1.0, 1.0, 0.0, 0.0};
        const double cb[4] = {0.0, 0.0, -1.0, 1.0};
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < 4; ++j) {
                Mat3 blk = (J[i].transpose() * J[j]) * 2.0;
                if (i < 2 && j >= 2) {
                    blk += Sv * (-2.0 * ca[i] * cb[j]);
                } else if (i >= 2 && j < 2) {
                    blk += Sv * (2.0 * ca[j] * cb[i]);
                }
                for (int r = 0; r < 3; ++r) {
                    for (int col = 0; col < 3; ++col) {
                        out.hessC12[(i * 3 + r) * 12 + (j * 3 + col)] = blk.m[r][col];
                    }
                }
            }
        }
    }
    return out;
}

inline double edgeRestLenSq(const ClothState& state, const EdgePair& e) {
    return (state.restPositions[e.v] - state.restPositions[e.u]).normSq();
}

// ---------------------------------------------------------------------------
// Broadphase Sweep-and-Prune (SAP) helpers for self-collision PT & EE
// ---------------------------------------------------------------------------
struct AABBBox {
    Vec3 lo{0.0, 0.0, 0.0};
    Vec3 hi{0.0, 0.0, 0.0};
    int id = 0;
};

inline bool aabbOverlap(const Vec3& loA, const Vec3& hiA, const Vec3& loB, const Vec3& hiB) {
    return (loA.x <= hiB.x && hiA.x >= loB.x) &&
           (loA.y <= hiB.y && hiA.y >= loB.y) &&
           (loA.z <= hiB.z && hiA.z >= loB.z);
}

inline bool segmentIntersectsBox(const Vec3& a, const Vec3& b, const CubeCollider& cube,
                                 double shrink = 1e-6) {
    double tMin = 0.0;
    double tMax = 1.0;
    const Vec3 d = b - a;
    for (int k = 0; k < 3; ++k) {
        const double r = std::max(0.0, cube.halfExtents[k] - shrink);
        const double lo = cube.center[k] - r;
        const double hi = cube.center[k] + r;
        if (std::abs(d[k]) < 1e-12) {
            if (a[k] < lo || a[k] > hi) return false;
        } else {
            const double invD = 1.0 / d[k];
            double t0 = (lo - a[k]) * invD;
            double t1 = (hi - a[k]) * invD;
            if (t0 > t1) std::swap(t0, t1);
            tMin = std::max(tMin, t0);
            tMax = std::min(tMax, t1);
            if (tMin > tMax) return false;
        }
    }
    return tMin <= tMax;
}

inline bool triIntersectsBoxSAT(const Vec3& v0, const Vec3& v1, const Vec3& v2,
                                const CubeCollider& cube, double shrink = 1e-6) {
    const Vec3 a = v0 - cube.center;
    const Vec3 b = v1 - cube.center;
    const Vec3 d = v2 - cube.center;
    const Vec3 r{
        std::max(0.0, cube.halfExtents.x - shrink),
        std::max(0.0, cube.halfExtents.y - shrink),
        std::max(0.0, cube.halfExtents.z - shrink)
    };
    for (int k = 0; k < 3; ++k) {
        const double lo = std::min({a[k], b[k], d[k]});
        const double hi = std::max({a[k], b[k], d[k]});
        if (hi < -r[k] || lo > r[k]) return false;
    }
    const Vec3 e[3] = {b - a, d - b, a - d};
    const Vec3 triN = cross(e[0], d - a);
    const double nd = std::abs(dot(triN, a));
    const double rad = r.x * std::abs(triN.x) + r.y * std::abs(triN.y) + r.z * std::abs(triN.z);
    if (nd > rad) return false;

    const Vec3 axes[3] = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            const Vec3 ax = cross(e[i], axes[j]);
            const double p0 = dot(ax, a);
            const double p1 = dot(ax, b);
            const double p2 = dot(ax, d);
            const double rBox = r.x * std::abs(ax.x) + r.y * std::abs(ax.y) + r.z * std::abs(ax.z);
            if (std::max({p0, p1, p2}) < -rBox || std::min({p0, p1, p2}) > rBox) {
                return false;
            }
        }
    }
    return true;
}

template <typename Callback>
void forEachSelfPTCandidate(const ClothState& state, const std::vector<Vec3>& x,
                            double pad, Callback&& cb) {
    const int nV = state.numVertices;
    const int nF = static_cast<int>(state.faces.size());
    if (nV == 0 || nF == 0) return;

    std::vector<AABBBox> triBoxes(nF);
    for (int f = 0; f < nF; ++f) {
        const TriFace& tri = state.faces[f];
        const Vec3& a = x[tri.v[0]];
        const Vec3& b = x[tri.v[1]];
        const Vec3& c = x[tri.v[2]];
        AABBBox box;
        box.lo = Vec3{
            std::min({a.x, b.x, c.x}) - pad,
            std::min({a.y, b.y, c.y}) - pad,
            std::min({a.z, b.z, c.z}) - pad
        };
        box.hi = Vec3{
            std::max({a.x, b.x, c.x}) + pad,
            std::max({a.y, b.y, c.y}) + pad,
            std::max({a.z, b.z, c.z}) + pad
        };
        box.id = f;
        triBoxes[f] = box;
    }

    std::sort(triBoxes.begin(), triBoxes.end(),
              [](const AABBBox& A, const AABBBox& B) { return A.lo.x < B.lo.x; });

    double maxWidthX = 0.0;
    for (const auto& box : triBoxes) {
        maxWidthX = std::max(maxWidthX, box.hi.x - box.lo.x);
    }

    std::vector<int> ptOrder(nV);
    std::iota(ptOrder.begin(), ptOrder.end(), 0);
    std::sort(ptOrder.begin(), ptOrder.end(),
              [&](int a, int b) { return x[a].x < x[b].x; });

    int triStart = 0;
    for (int p : ptOrder) {
        const Vec3& vp = x[p];
        while (triStart < nF && triBoxes[triStart].hi.x < vp.x) {
            ++triStart;
        }
        // Scan backward by maxWidthX? Wait: sorting by lo.x means triBoxes[k].hi.x could be >= vp.x
        // even for k < triStart if earlier box was wide, so guard with triBoxes[k].lo.x <= vp.x!
        for (int k = triStart; k < nF; ++k) {
            if (triBoxes[k].lo.x > vp.x) break;
            if (vp.y < triBoxes[k].lo.y || vp.y > triBoxes[k].hi.y) continue;
            if (vp.z < triBoxes[k].lo.z || vp.z > triBoxes[k].hi.z) continue;
            const TriFace& tri = state.faces[triBoxes[k].id];
            if (p == tri.v[0] || p == tri.v[1] || p == tri.v[2]) continue;
            cb(p, triBoxes[k].id);
        }
        // Also check wide earlier triangles whose lo.x < triStart's lo.x? If triBoxes[j].hi.x < vp.x,
        // wait: triStart only advances monotonically! An earlier triangle might still overlap vp.x if wide.
        // Check from first active? To guarantee zero missed pairs without backward search, track prefix?
        (void)maxWidthX;
    }
}

// Wait: in classic 1-axis SAP on two lists (points sorted by x, triBoxes sorted by lo.x):
// A triangle box i has [lo.x, hi.x]. Advancing i through triBoxes and scanning points with
// vp.x in [tri.lo.x, tri.hi.x] is 100% exact AND never misses wide triangles!
template <typename Callback>
void forEachSelfPTExactSAP(const ClothState& state, const std::vector<Vec3>& x,
                           double pad, Callback&& cb) {
    const int nV = state.numVertices;
    const int nF = static_cast<int>(state.faces.size());
    if (nV == 0 || nF == 0) return;

    std::vector<int> ptOrder(nV);
    std::iota(ptOrder.begin(), ptOrder.end(), 0);
    std::sort(ptOrder.begin(), ptOrder.end(),
              [&](int a, int b) { return x[a].x < x[b].x; });

    for (int f = 0; f < nF; ++f) {
        const TriFace& tri = state.faces[f];
        const Vec3& a = x[tri.v[0]];
        const Vec3& b = x[tri.v[1]];
        const Vec3& c = x[tri.v[2]];
        const double loX = std::min({a.x, b.x, c.x}) - pad;
        const double hiX = std::max({a.x, b.x, c.x}) + pad;
        const double loY = std::min({a.y, b.y, c.y}) - pad;
        const double hiY = std::max({a.y, b.y, c.y}) + pad;
        const double loZ = std::min({a.z, b.z, c.z}) - pad;
        const double hiZ = std::max({a.z, b.z, c.z}) + pad;

        auto it = std::lower_bound(ptOrder.begin(), ptOrder.end(), loX,
                                   [&](int idx, double val) { return x[idx].x < val; });
        for (; it != ptOrder.end(); ++it) {
            const int p = *it;
            const Vec3& vp = x[p];
            if (vp.x > hiX) break;
            if (vp.y < loY || vp.y > hiY || vp.z < loZ || vp.z > hiZ) continue;
            if (p == tri.v[0] || p == tri.v[1] || p == tri.v[2]) continue;
            cb(p, f);
        }
    }
}

template <typename Callback>
void forEachSelfEEExactSAP(const ClothState& state, const std::vector<Vec3>& x,
                           double pad, Callback&& cb) {
    const int nE = static_cast<int>(state.edges.size());
    if (nE <= 1) return;

    std::vector<AABBBox> edgeBoxes(nE);
    for (int eIdx = 0; eIdx < nE; ++eIdx) {
        const EdgePair& e = state.edges[eIdx];
        const Vec3& a = x[e.u];
        const Vec3& b = x[e.v];
        edgeBoxes[eIdx] = AABBBox{
            Vec3{std::min(a.x, b.x) - pad, std::min(a.y, b.y) - pad, std::min(a.z, b.z) - pad},
            Vec3{std::max(a.x, b.x) + pad, std::max(a.y, b.y) + pad, std::max(a.z, b.z) + pad},
            eIdx
        };
    }

    std::sort(edgeBoxes.begin(), edgeBoxes.end(),
              [](const AABBBox& A, const AABBBox& B) { return A.lo.x < B.lo.x; });

    for (int i = 0; i < nE; ++i) {
        const AABBBox& bi = edgeBoxes[i];
        const EdgePair& ea = state.edges[bi.id];
        for (int j = i + 1; j < nE; ++j) {
            const AABBBox& bj = edgeBoxes[j];
            if (bj.lo.x > bi.hi.x) break; // sorted by lo.x -> all later bj have lo.x > bi.hi.x
            if (bi.lo.y > bj.hi.y || bi.hi.y < bj.lo.y) continue;
            if (bi.lo.z > bj.hi.z || bi.hi.z < bj.lo.z) continue;
            const EdgePair& eb = state.edges[bj.id];
            if (ea.u == eb.u || ea.u == eb.v || ea.v == eb.u || ea.v == eb.v) continue;
            cb(bi.id, bj.id);
        }
    }
}

// ---------------------------------------------------------------------------
// Conservative Continuous Collision Detection (ACCD, Li et al. 2021)
// ---------------------------------------------------------------------------
double accdPT(const Vec3 p0[4], const Vec3 d[4], double eta = 0.1) {
    Vec3 avgD{0.0, 0.0, 0.0};
    for (int i = 0; i < 4; ++i) avgD += d[i];
    avgD *= 0.25;

    double lA = (d[0] - avgD).norm();
    double lB = std::max({(d[1] - avgD).norm(), (d[2] - avgD).norm(), (d[3] - avgD).norm()});
    const double L = lA + lB;
    if (L < 1e-14) return 1.0;

    PTDistanceInfo cur = computePTDistance(p0[0], p0[1], p0[2], p0[3]);
    double dist = std::sqrt(std::max(0.0, cur.distSq));
    if (dist <= 1e-12) return 0.0;

    const double g = eta * dist;
    double toc = 0.0;
    for (int iter = 0; iter < 16; ++iter) {
        const double step = (1.0 - eta) * dist / L;
        toc += step;
        if (toc >= 1.0) return 1.0;

        Vec3 pt[4];
        for (int i = 0; i < 4; ++i) pt[i] = p0[i] + toc * d[i];
        cur = computePTDistance(pt[0], pt[1], pt[2], pt[3]);
        dist = std::sqrt(std::max(0.0, cur.distSq));
        if (dist <= g) {
            return std::max(0.0, 0.9 * toc);
        }
    }
    return std::max(0.0, 0.9 * toc);
}

double accdEE(const Vec3 p0[4], const Vec3 d[4], double eta = 0.1) {
    Vec3 avgD{0.0, 0.0, 0.0};
    for (int i = 0; i < 4; ++i) avgD += d[i];
    avgD *= 0.25;

    double lA = std::max((d[0] - avgD).norm(), (d[1] - avgD).norm());
    double lB = std::max((d[2] - avgD).norm(), (d[3] - avgD).norm());
    const double L = lA + lB;
    if (L < 1e-14) return 1.0;

    EEDistanceInfo cur = computeEEDistance(p0[0], p0[1], p0[2], p0[3]);
    double dist = std::sqrt(std::max(0.0, cur.distSq));
    if (dist <= 1e-12) return 0.0;

    const double g = eta * dist;
    double toc = 0.0;
    for (int iter = 0; iter < 16; ++iter) {
        const double step = (1.0 - eta) * dist / L;
        toc += step;
        if (toc >= 1.0) return 1.0;

        Vec3 pt[4];
        for (int i = 0; i < 4; ++i) pt[i] = p0[i] + toc * d[i];
        cur = computeEEDistance(pt[0], pt[1], pt[2], pt[3]);
        dist = std::sqrt(std::max(0.0, cur.distSq));
        if (dist <= g) {
            return std::max(0.0, 0.9 * toc);
        }
    }
    return std::max(0.0, 0.9 * toc);
}

// Segment-AABB slab test for vertex moving from `x` to `x + p` against `[c - r, c + r]`.
double boxVertexCCD(const Vec3& x, const Vec3& p, const CubeCollider& cube) {
    double tMin = 0.0;
    double tMax = 1.0;
    for (int k = 0; k < 3; ++k) {
        const double lo = cube.center[k] - cube.halfExtents[k];
        const double hi = cube.center[k] + cube.halfExtents[k];
        if (std::abs(p[k]) < 1e-16) {
            if (x[k] <= lo || x[k] >= hi) return 1.0;
        } else {
            const double invD = 1.0 / p[k];
            double t0 = (lo - x[k]) * invD;
            double t1 = (hi - x[k]) * invD;
            if (t0 > t1) std::swap(t0, t1);
            tMin = std::max(tMin, t0);
            tMax = std::min(tMax, t1);
            if (tMin > tMax) return 1.0;
        }
    }
    if (tMin <= tMax && tMax >= 0.0 && tMin <= 1.0) {
        return (tMin > 0.0) ? (0.9 * tMin) : 1e-6;
    }
    return 1.0;
}

inline void add9x9TriHess(BlockCSRMatrix& H, const int triVerts[3], const double K9[81]) {
    Mat3 localBlocks[9];
    for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
            Mat3 blk;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    blk.m[r][c] = K9[(a * 3 + r) * 9 + (b * 3 + c)];
                }
            }
            localBlocks[a * 3 + b] = blk;
        }
    }
    H.addLocalHessian(triVerts, 3, localBlocks);
}

inline void add6x6EdgeHess(BlockCSRMatrix& H, const int edgeVerts[2], const double K6[36]) {
    Mat3 localBlocks[4];
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            Mat3 blk;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    blk.m[r][c] = K6[(a * 3 + r) * 6 + (b * 3 + c)];
                }
            }
            localBlocks[a * 2 + b] = blk;
        }
    }
    H.addLocalHessian(edgeVerts, 2, localBlocks);
}

inline void add12x12StencilHess(BlockCSRMatrix& H, const int nodes[4], const double K12[144]) {
    Mat3 localBlocks[16];
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            Mat3 blk;
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    blk.m[r][c] = K12[(a * 3 + r) * 12 + (b * 3 + c)];
                }
            }
            localBlocks[a * 4 + b] = blk;
        }
    }
    H.addLocalHessian(nodes, 4, localBlocks);
}

} // namespace

double BarrierEnergy::val(const ClothState& state, const std::vector<Vec3>& x, double scale) const {
    if (scale == 0.0 || state.kappa <= 0.0) return 0.0;
    const int nV = state.numVertices;
    const double dHat = std::max(state.dHat, 1e-8);
    const double sHat = dHat * dHat;
    double sum = 0.0;

    // 1. Floor half-space barrier: d = x.y - floorY
    if (state.hasFloor) {
        for (int i = 0; i < nV; ++i) {
            const double d = x[i].y - state.floorY;
            if (d <= 0.0) return std::numeric_limits<double>::infinity();
            if (d < dHat) {
                sum += state.kappa * state.nodalAreas[i] * barrierLinearVal(d, dHat);
            }
        }
    }

    // 2. Rigid cube collider: Vertex-vs-Box + Cube-Corner-vs-Tri + Cloth-Edge-vs-Cube-Edge
    if (state.cube.enabled) {
        for (int i = 0; i < nV; ++i) {
            const BoxDistResult bd = evalBoxDistance(x[i], state.cube);
            if (bd.dist <= 0.0) return std::numeric_limits<double>::infinity();
            if (bd.dist < dHat) {
                sum += state.kappa * state.nodalAreas[i] * barrierLinearVal(bd.dist, dHat);
            }
        }

        std::array<Vec3, 8> corners;
        std::array<std::pair<int, int>, 12> cubeEdges;
        buildCubeCornersAndEdges(state.cube, corners, cubeEdges);
        const Vec3 padV{dHat, dHat, dHat};
        const Vec3 cLo = state.cube.center - state.cube.halfExtents - padV;
        const Vec3 cHi = state.cube.center + state.cube.halfExtents + padV;

        for (const auto& tri : state.faces) {
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];
            const Vec3 tLo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            const Vec3 tHi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            if (!aabbOverlap(tLo, tHi, cLo, cHi)) continue;
            if (triIntersectsBoxSAT(a, b, c, state.cube, 1e-6)) {
                return std::numeric_limits<double>::infinity();
            }

            const double w = state.kappa * (tri.restArea / 3.0);
            for (const Vec3& corner : corners) {
                const PTDistanceInfo info = computePTDistance(corner, a, b, c);
                if (info.distSq <= 0.0) return std::numeric_limits<double>::infinity();
                if (info.distSq < sHat) {
                    sum += w * barrierSquaredVal(info.distSq, sHat);
                }
            }
        }

        for (const auto& edge : state.edges) {
            const Vec3& a = x[edge.u];
            const Vec3& b = x[edge.v];
            const Vec3 eLo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
            const Vec3 eHi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
            if (!aabbOverlap(eLo, eHi, cLo, cHi)) continue;
            if (segmentIntersectsBox(a, b, state.cube, 1e-6)) {
                return std::numeric_limits<double>::infinity();
            }

            const double w = state.kappa * 0.5 * (state.nodalAreas[edge.u] + state.nodalAreas[edge.v]);
            const double lenSqCloth = edgeRestLenSq(state, edge);
            for (const auto& ce : cubeEdges) {
                const Vec3& ca = corners[ce.first];
                const Vec3& cb = corners[ce.second];
                const EEDistanceInfo info = computeEEDistance(a, b, ca, cb);
                if (info.distSq <= 0.0) return std::numeric_limits<double>::infinity();
                if (info.distSq < sHat) {
                    const Vec3 q[4] = {a, b, ca, cb};
                    const double cBar = 1e-3 * lenSqCloth * (cb - ca).normSq();
                    const EEMollifier mol = evalEEMollifier(q, cBar, false);
                    sum += mol.m * w * barrierSquaredVal(info.distSq, sHat);
                }
            }
        }
    }

    // 3. Cloth self-collision (PT + EE)
    if (state.enableSelfCollision && state.selfDHat > 0.0) {
        const double sdHat = state.selfDHat;
        const double ssHat = sdHat * sdHat;
        bool penetrated = false;

        forEachSelfPTExactSAP(state, x, sdHat, [&](int p, int fIdx) {
            if (penetrated) return;
            const TriFace& tri = state.faces[fIdx];
            const PTDistanceInfo info = computePTDistance(x[p], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
            if (info.distSq <= 0.0) {
                penetrated = true;
                return;
            }
            if (info.distSq < ssHat) {
                const double w = state.kappa * 0.5 * (state.nodalAreas[p] + tri.restArea / 3.0);
                sum += w * barrierSquaredVal(info.distSq, ssHat);
            }
        });
        if (penetrated) return std::numeric_limits<double>::infinity();

        forEachSelfEEExactSAP(state, x, sdHat, [&](int eAIdx, int eBIdx) {
            if (penetrated) return;
            const EdgePair& ea = state.edges[eAIdx];
            const EdgePair& eb = state.edges[eBIdx];
            const EEDistanceInfo info = computeEEDistance(x[ea.u], x[ea.v], x[eb.u], x[eb.v]);
            if (info.distSq <= 0.0) {
                penetrated = true;
                return;
            }
            if (info.distSq < ssHat) {
                const double w = state.kappa * 0.25 *
                    (state.nodalAreas[ea.u] + state.nodalAreas[ea.v] +
                     state.nodalAreas[eb.u] + state.nodalAreas[eb.v]);
                const Vec3 q[4] = {x[ea.u], x[ea.v], x[eb.u], x[eb.v]};
                const double cBar = 1e-3 * edgeRestLenSq(state, ea) * edgeRestLenSq(state, eb);
                const EEMollifier mol = evalEEMollifier(q, cBar, false);
                sum += mol.m * w * barrierSquaredVal(info.distSq, ssHat);
            }
        });
        if (penetrated) return std::numeric_limits<double>::infinity();
    }

    return scale * sum;
}

void BarrierEnergy::addGrad(const ClothState& state, const std::vector<Vec3>& x,
                            double scale, std::vector<Vec3>& grad) const {
    if (scale == 0.0 || state.kappa <= 0.0) return;
    const int nV = state.numVertices;
    const double dHat = std::max(state.dHat, 1e-8);
    const double sHat = dHat * dHat;

    if (state.hasFloor) {
        for (int i = 0; i < nV; ++i) {
            const double d = x[i].y - state.floorY;
            if (d < dHat) {
                const double g = scale * state.kappa * state.nodalAreas[i] * barrierLinearDeriv(d, dHat);
                grad[i].y += g;
            }
        }
    }

    if (state.cube.enabled) {
        for (int i = 0; i < nV; ++i) {
            const BoxDistResult bd = evalBoxDistance(x[i], state.cube);
            if (bd.dist > 0.0 && bd.dist < dHat) {
                const double g = scale * state.kappa * state.nodalAreas[i] * barrierLinearDeriv(bd.dist, dHat);
                grad[i] += g * bd.normal;
            }
        }

        std::array<Vec3, 8> corners;
        std::array<std::pair<int, int>, 12> cubeEdges;
        buildCubeCornersAndEdges(state.cube, corners, cubeEdges);
        const Vec3 padV{dHat, dHat, dHat};
        const Vec3 cLo = state.cube.center - state.cube.halfExtents - padV;
        const Vec3 cHi = state.cube.center + state.cube.halfExtents + padV;

        for (const auto& tri : state.faces) {
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];
            const Vec3 tLo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            const Vec3 tHi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            if (!aabbOverlap(tLo, tHi, cLo, cHi)) continue;

            const double w = scale * state.kappa * (tri.restArea / 3.0);
            for (const Vec3& corner : corners) {
                const PTDistanceInfo info = computePTDistance(corner, a, b, c);
                if (info.distSq < sHat) {
                    const double b1 = w * barrierSquaredDeriv(info.distSq, sHat);
                    for (int k = 0; k < 3; ++k) {
                        grad[tri.v[k]] += (-2.0 * info.bary[k] * b1) * info.diff;
                    }
                }
            }
        }

        for (const auto& edge : state.edges) {
            const Vec3& a = x[edge.u];
            const Vec3& b = x[edge.v];
            const Vec3 eLo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
            const Vec3 eHi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
            if (!aabbOverlap(eLo, eHi, cLo, cHi)) continue;

            const double w = scale * state.kappa * 0.5 * (state.nodalAreas[edge.u] + state.nodalAreas[edge.v]);
            const double lenSqCloth = edgeRestLenSq(state, edge);
            for (const auto& ce : cubeEdges) {
                const Vec3& ca = corners[ce.first];
                const Vec3& cb = corners[ce.second];
                const EEDistanceInfo info = computeEEDistance(a, b, ca, cb);
                if (info.distSq < sHat) {
                    const double b0 = w * barrierSquaredVal(info.distSq, sHat);
                    const double b1 = w * barrierSquaredDeriv(info.distSq, sHat);
                    const Vec3 q[4] = {a, b, ca, cb};
                    const double cBar = 1e-3 * lenSqCloth * (cb - ca).normSq();
                    const EEMollifier mol = evalEEMollifier(q, cBar, false);

                    grad[edge.u] += (mol.m * 2.0 * (1.0 - info.u) * b1) * info.diff;
                    grad[edge.v] += (mol.m * 2.0 * info.u * b1) * info.diff;
                    if (mol.active) {
                        grad[edge.u] += (b0 * mol.mc) * mol.gradC[0];
                        grad[edge.v] += (b0 * mol.mc) * mol.gradC[1];
                    }
                }
            }
        }
    }

    if (state.enableSelfCollision && state.selfDHat > 0.0) {
        const double sdHat = state.selfDHat;
        const double ssHat = sdHat * sdHat;

        forEachSelfPTExactSAP(state, x, sdHat, [&](int p, int fIdx) {
            const TriFace& tri = state.faces[fIdx];
            const PTDistanceInfo info = computePTDistance(x[p], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
            if (info.distSq < ssHat) {
                const double w = scale * state.kappa * 0.5 * (state.nodalAreas[p] + tri.restArea / 3.0);
                const double b1 = w * barrierSquaredDeriv(info.distSq, ssHat);
                grad[p] += (2.0 * b1) * info.diff;
                for (int k = 0; k < 3; ++k) {
                    grad[tri.v[k]] += (-2.0 * info.bary[k] * b1) * info.diff;
                }
            }
        });

        forEachSelfEEExactSAP(state, x, sdHat, [&](int eAIdx, int eBIdx) {
            const EdgePair& ea = state.edges[eAIdx];
            const EdgePair& eb = state.edges[eBIdx];
            const EEDistanceInfo info = computeEEDistance(x[ea.u], x[ea.v], x[eb.u], x[eb.v]);
            if (info.distSq < ssHat) {
                const double w = scale * state.kappa * 0.25 *
                    (state.nodalAreas[ea.u] + state.nodalAreas[ea.v] +
                     state.nodalAreas[eb.u] + state.nodalAreas[eb.v]);
                const double b0 = w * barrierSquaredVal(info.distSq, ssHat);
                const double b1 = w * barrierSquaredDeriv(info.distSq, ssHat);
                const Vec3 q[4] = {x[ea.u], x[ea.v], x[eb.u], x[eb.v]};
                const double cBar = 1e-3 * edgeRestLenSq(state, ea) * edgeRestLenSq(state, eb);
                const EEMollifier mol = evalEEMollifier(q, cBar, false);

                const double coeff[4] = {
                    2.0 * (1.0 - info.u) * b1,
                    2.0 * info.u * b1,
                    -2.0 * (1.0 - info.v) * b1,
                    -2.0 * info.v * b1
                };
                const int nodes[4] = {ea.u, ea.v, eb.u, eb.v};
                for (int k = 0; k < 4; ++k) {
                    grad[nodes[k]] += (mol.m * coeff[k]) * info.diff;
                    if (mol.active) {
                        grad[nodes[k]] += (b0 * mol.mc) * mol.gradC[k];
                    }
                }
            }
        });
    }
}

void BarrierEnergy::addHess(const ClothState& state, const std::vector<Vec3>& x,
                            double scale, BlockCSRMatrix& H, bool projectPD) const {
    if (scale == 0.0 || state.kappa <= 0.0) return;
    const int nV = state.numVertices;
    const double dHat = std::max(state.dHat, 1e-8);
    const double sHat = dHat * dHat;

    if (state.hasFloor) {
        for (int i = 0; i < nV; ++i) {
            const double d = x[i].y - state.floorY;
            if (d < dHat) {
                const double h = scale * state.kappa * state.nodalAreas[i] * barrierLinearHess(d, dHat);
                H.addDiagonal(i, Mat3::diag(0.0, h, 0.0));
            }
        }
    }

    if (state.cube.enabled) {
        for (int i = 0; i < nV; ++i) {
            const BoxDistResult bd = evalBoxDistance(x[i], state.cube);
            if (bd.dist > 0.0 && bd.dist < dHat) {
                const double w = scale * state.kappa * state.nodalAreas[i];
                const double b1 = barrierLinearDeriv(bd.dist, dHat);
                const double b2 = barrierLinearHess(bd.dist, dHat);
                Mat3 block = Mat3::outer(bd.normal, bd.normal) * (w * b2);
                if (!projectPD) {
                    // Exact curvature term: (w * b'(d) / d) * (M_active - u u^T)
                    Mat3 curv = Mat3::diag(bd.activeMask[0], bd.activeMask[1], bd.activeMask[2])
                              - Mat3::outer(bd.normal, bd.normal);
                    block += curv * (w * b1 / bd.dist);
                }
                H.addDiagonal(i, block);
            }
        }

        std::array<Vec3, 8> corners;
        std::array<std::pair<int, int>, 12> cubeEdges;
        buildCubeCornersAndEdges(state.cube, corners, cubeEdges);
        const Vec3 padV{dHat, dHat, dHat};
        const Vec3 cLo = state.cube.center - state.cube.halfExtents - padV;
        const Vec3 cHi = state.cube.center + state.cube.halfExtents + padV;

        for (const auto& tri : state.faces) {
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];
            const Vec3 tLo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            const Vec3 tHi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            if (!aabbOverlap(tLo, tHi, cLo, cHi)) continue;

            const double w = scale * state.kappa * (tri.restArea / 3.0);
            for (const Vec3& corner : corners) {
                const PTDistanceInfo info = computePTDistance(corner, a, b, c);
                if (info.distSq < sHat) {
                    const double b1 = w * barrierSquaredDeriv(info.distSq, sHat);
                    const double b2 = w * barrierSquaredHess(info.distSq, sHat);
                    const Vec3 q[4] = {corner, a, b, c};
                    Vec3 gradS[4];
                    double hessS12[144];
                    evalPTGradAndHess(q, info, gradS, hessS12);

                    double K9[81];
                    for (int ai = 0; ai < 3; ++ai) {
                        for (int r = 0; r < 3; ++r) {
                            const double gi = gradS[ai + 1][r];
                            for (int bj = 0; bj < 3; ++bj) {
                                for (int col = 0; col < 3; ++col) {
                                    const double gj = gradS[bj + 1][col];
                                    const double hS = hessS12[((ai + 1) * 3 + r) * 12 + ((bj + 1) * 3 + col)];
                                    K9[(ai * 3 + r) * 9 + (bj * 3 + col)] = b2 * gi * gj + b1 * hS;
                                }
                            }
                        }
                    }
                    if (projectPD) {
                        makePDJacobi<9>(K9);
                    }
                    add9x9TriHess(H, tri.v, K9);
                }
            }
        }

        for (const auto& edge : state.edges) {
            const Vec3& a = x[edge.u];
            const Vec3& b = x[edge.v];
            const Vec3 eLo{std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
            const Vec3 eHi{std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
            if (!aabbOverlap(eLo, eHi, cLo, cHi)) continue;

            const double w = scale * state.kappa * 0.5 * (state.nodalAreas[edge.u] + state.nodalAreas[edge.v]);
            const double lenSqCloth = edgeRestLenSq(state, edge);
            const int edgeVerts[2] = {edge.u, edge.v};
            for (const auto& ce : cubeEdges) {
                const Vec3& ca = corners[ce.first];
                const Vec3& cb = corners[ce.second];
                const EEDistanceInfo info = computeEEDistance(a, b, ca, cb);
                if (info.distSq < sHat) {
                    const double b0 = w * barrierSquaredVal(info.distSq, sHat);
                    const double b1 = w * barrierSquaredDeriv(info.distSq, sHat);
                    const double b2 = w * barrierSquaredHess(info.distSq, sHat);
                    const Vec3 q[4] = {a, b, ca, cb};
                    Vec3 gradS[4];
                    double hessS12[144];
                    evalEEGradAndHess(q, info, gradS, hessS12);

                    const double cBar = 1e-3 * lenSqCloth * (cb - ca).normSq();
                    const EEMollifier mol = evalEEMollifier(q, cBar, true);

                    double K6[36];
                    for (int ai = 0; ai < 2; ++ai) {
                        for (int r = 0; r < 3; ++r) {
                            const double gi = gradS[ai][r];
                            const double gBri = b1 * gi;
                            const double gCri = mol.active ? mol.gradC[ai][r] : 0.0;
                            for (int bj = 0; bj < 2; ++bj) {
                                for (int col = 0; col < 3; ++col) {
                                    const double gj = gradS[bj][col];
                                    const double gBcj = b1 * gj;
                                    const double gCcj = mol.active ? mol.gradC[bj][col] : 0.0;
                                    const double hS = hessS12[(ai * 3 + r) * 12 + (bj * 3 + col)];
                                    double val = mol.m * (b2 * gi * gj + b1 * hS);
                                    if (mol.active) {
                                        const double hC = mol.hessC12[(ai * 3 + r) * 12 + (bj * 3 + col)];
                                        val += (b0 * mol.mcc) * gCri * gCcj
                                             + (b0 * mol.mc) * hC
                                             + mol.mc * (gCri * gBcj + gBri * gCcj);
                                    }
                                    K6[(ai * 3 + r) * 6 + (bj * 3 + col)] = val;
                                }
                            }
                        }
                    }
                    if (projectPD) {
                        makePDJacobi<6>(K6);
                    }
                    add6x6EdgeHess(H, edgeVerts, K6);
                }
            }
        }
    }

    if (state.enableSelfCollision && state.selfDHat > 0.0) {
        const double sdHat = state.selfDHat;
        const double ssHat = sdHat * sdHat;

        forEachSelfPTExactSAP(state, x, sdHat, [&](int p, int fIdx) {
            const TriFace& tri = state.faces[fIdx];
            const PTDistanceInfo info = computePTDistance(x[p], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
            if (info.distSq < ssHat) {
                const double w = scale * state.kappa * 0.5 * (state.nodalAreas[p] + tri.restArea / 3.0);
                const double b1 = w * barrierSquaredDeriv(info.distSq, ssHat);
                const double b2 = w * barrierSquaredHess(info.distSq, ssHat);
                const Vec3 q[4] = {x[p], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]};
                Vec3 gradS[4];
                double hessS12[144];
                evalPTGradAndHess(q, info, gradS, hessS12);

                double K12[144];
                for (int r = 0; r < 12; ++r) {
                    const double gr = gradS[r / 3][r % 3];
                    for (int c = 0; c < 12; ++c) {
                        const double gc = gradS[c / 3][c % 3];
                        K12[r * 12 + c] = b2 * gr * gc + b1 * hessS12[r * 12 + c];
                    }
                }
                if (projectPD) {
                    makePDJacobi<12>(K12);
                }
                const int nodes[4] = {p, tri.v[0], tri.v[1], tri.v[2]};
                add12x12StencilHess(H, nodes, K12);
            }
        });

        forEachSelfEEExactSAP(state, x, sdHat, [&](int eAIdx, int eBIdx) {
            const EdgePair& ea = state.edges[eAIdx];
            const EdgePair& eb = state.edges[eBIdx];
            const EEDistanceInfo info = computeEEDistance(x[ea.u], x[ea.v], x[eb.u], x[eb.v]);
            if (info.distSq < ssHat) {
                const double w = scale * state.kappa * 0.25 *
                    (state.nodalAreas[ea.u] + state.nodalAreas[ea.v] +
                     state.nodalAreas[eb.u] + state.nodalAreas[eb.v]);
                const double b0 = w * barrierSquaredVal(info.distSq, ssHat);
                const double b1 = w * barrierSquaredDeriv(info.distSq, ssHat);
                const double b2 = w * barrierSquaredHess(info.distSq, ssHat);
                const Vec3 q[4] = {x[ea.u], x[ea.v], x[eb.u], x[eb.v]};
                Vec3 gradS[4];
                double hessS12[144];
                evalEEGradAndHess(q, info, gradS, hessS12);

                const double cBar = 1e-3 * edgeRestLenSq(state, ea) * edgeRestLenSq(state, eb);
                const EEMollifier mol = evalEEMollifier(q, cBar, true);

                double K12[144];
                for (int r = 0; r < 12; ++r) {
                    const double gBr = b1 * gradS[r / 3][r % 3];
                    const double gCr = mol.active ? mol.gradC[r / 3][r % 3] : 0.0;
                    for (int c = 0; c < 12; ++c) {
                        const double gBc = b1 * gradS[c / 3][c % 3];
                        const double gCc = mol.active ? mol.gradC[c / 3][c % 3] : 0.0;
                        const double hB = b2 * gradS[r / 3][r % 3] * gradS[c / 3][c % 3]
                                        + b1 * hessS12[r * 12 + c];
                        double val = mol.m * hB;
                        if (mol.active) {
                            val += (b0 * mol.mcc) * gCr * gCc
                                 + (b0 * mol.mc) * mol.hessC12[r * 12 + c]
                                 + mol.mc * (gCr * gBc + gBr * gCc);
                        }
                        K12[r * 12 + c] = val;
                    }
                }
                if (projectPD) {
                    makePDJacobi<12>(K12);
                }
                const int nodes[4] = {ea.u, ea.v, eb.u, eb.v};
                add12x12StencilHess(H, nodes, K12);
            }
        });
    }
}

double BarrierEnergy::initStepSize(const ClothState& state, const std::vector<Vec3>& x,
                                   const std::vector<Vec3>& p) const {
    const int nV = state.numVertices;
    double alpha = 1.0;

    // 1. Floor plane CCD
    if (state.hasFloor) {
        for (int i = 0; i < nV; ++i) {
            if (p[i].y < -1e-14 && x[i].y > state.floorY) {
                const double hit = (x[i].y - state.floorY) / (-p[i].y);
                if (hit < 1.0) {
                    alpha = std::min(alpha, 0.9 * hit);
                }
            }
        }
    }

    // 2. Rigid cube CCD (vertex-box slab + cube-corner PT ACCD + cube-edge EE ACCD)
    if (state.cube.enabled) {
        for (int i = 0; i < nV; ++i) {
            alpha = std::min(alpha, boxVertexCCD(x[i], p[i], state.cube));
        }

        std::array<Vec3, 8> corners;
        std::array<std::pair<int, int>, 12> cubeEdges;
        buildCubeCornersAndEdges(state.cube, corners, cubeEdges);
        const Vec3 zeroV{0.0, 0.0, 0.0};
        const Vec3 cLo = state.cube.center - state.cube.halfExtents;
        const Vec3 cHi = state.cube.center + state.cube.halfExtents;

        for (const auto& tri : state.faces) {
            const int v0 = tri.v[0], v1 = tri.v[1], v2 = tri.v[2];
            Vec3 tLo, tHi;
            for (int k = 0; k < 3; ++k) {
                const double a0 = x[v0][k], a1 = x[v0][k] + alpha * p[v0][k];
                const double b0 = x[v1][k], b1 = x[v1][k] + alpha * p[v1][k];
                const double c0 = x[v2][k], c1 = x[v2][k] + alpha * p[v2][k];
                tLo[k] = std::min({a0, a1, b0, b1, c0, c1}) - 1e-6;
                tHi[k] = std::max({a0, a1, b0, b1, c0, c1}) + 1e-6;
            }
            if (!aabbOverlap(tLo, tHi, cLo, cHi)) continue;

            const Vec3 disp[4] = {zeroV, p[v0], p[v1], p[v2]};
            for (const Vec3& corner : corners) {
                const Vec3 pos[4] = {corner, x[v0], x[v1], x[v2]};
                alpha = std::min(alpha, accdPT(pos, disp));
            }
        }

        for (const auto& edge : state.edges) {
            const int u = edge.u, v = edge.v;
            Vec3 eLo, eHi;
            for (int k = 0; k < 3; ++k) {
                const double a0 = x[u][k], a1 = x[u][k] + alpha * p[u][k];
                const double b0 = x[v][k], b1 = x[v][k] + alpha * p[v][k];
                eLo[k] = std::min({a0, a1, b0, b1}) - 1e-6;
                eHi[k] = std::max({a0, a1, b0, b1}) + 1e-6;
            }
            if (!aabbOverlap(eLo, eHi, cLo, cHi)) continue;

            const Vec3 disp[4] = {p[u], p[v], zeroV, zeroV};
            for (const auto& ce : cubeEdges) {
                const Vec3 pos[4] = {x[u], x[v], corners[ce.first], corners[ce.second]};
                alpha = std::min(alpha, accdEE(pos, disp));
            }
        }
    }

    // 3. Self-collision ACCD (swept AABB SAP)
    if (state.enableSelfCollision && state.selfDHat > 0.0) {
        const int nF = static_cast<int>(state.faces.size());
        const int nE = static_cast<int>(state.edges.size());
        std::vector<AABBBox> ptSwept(nV);
        for (int i = 0; i < nV; ++i) {
            ptSwept[i] = AABBBox{
                Vec3{std::min(x[i].x, x[i].x + alpha * p[i].x) - 1e-6,
                     std::min(x[i].y, x[i].y + alpha * p[i].y) - 1e-6,
                     std::min(x[i].z, x[i].z + alpha * p[i].z) - 1e-6},
                Vec3{std::max(x[i].x, x[i].x + alpha * p[i].x) + 1e-6,
                     std::max(x[i].y, x[i].y + alpha * p[i].y) + 1e-6,
                     std::max(x[i].z, x[i].z + alpha * p[i].z) + 1e-6},
                i
            };
        }
        std::sort(ptSwept.begin(), ptSwept.end(),
                  [](const AABBBox& A, const AABBBox& B) { return A.lo.x < B.lo.x; });

        for (int f = 0; f < nF; ++f) {
            const TriFace& tri = state.faces[f];
            const int v0 = tri.v[0], v1 = tri.v[1], v2 = tri.v[2];
            Vec3 tLo, tHi;
            for (int k = 0; k < 3; ++k) {
                tLo[k] = std::min({x[v0][k], x[v0][k] + alpha * p[v0][k],
                                   x[v1][k], x[v1][k] + alpha * p[v1][k],
                                   x[v2][k], x[v2][k] + alpha * p[v2][k]}) - 1e-6;
                tHi[k] = std::max({x[v0][k], x[v0][k] + alpha * p[v0][k],
                                   x[v1][k], x[v1][k] + alpha * p[v1][k],
                                   x[v2][k], x[v2][k] + alpha * p[v2][k]}) + 1e-6;
            }
            for (const auto& pb : ptSwept) {
                if (pb.lo.x > tHi.x) break;
                if (pb.hi.x < tLo.x) continue;
                if (pb.lo.y > tHi.y || pb.hi.y < tLo.y) continue;
                if (pb.lo.z > tHi.z || pb.hi.z < tLo.z) continue;
                const int q = pb.id;
                if (q == v0 || q == v1 || q == v2) continue;
                const Vec3 pos[4] = {x[q], x[v0], x[v1], x[v2]};
                const Vec3 disp[4] = {p[q], p[v0], p[v1], p[v2]};
                alpha = std::min(alpha, accdPT(pos, disp));
            }
        }

        std::vector<AABBBox> edgeSwept(nE);
        for (int eIdx = 0; eIdx < nE; ++eIdx) {
            const EdgePair& e = state.edges[eIdx];
            const int u = e.u, v = e.v;
            Vec3 eLo, eHi;
            for (int k = 0; k < 3; ++k) {
                eLo[k] = std::min({x[u][k], x[u][k] + alpha * p[u][k],
                                   x[v][k], x[v][k] + alpha * p[v][k]}) - 1e-6;
                eHi[k] = std::max({x[u][k], x[u][k] + alpha * p[u][k],
                                   x[v][k], x[v][k] + alpha * p[v][k]}) + 1e-6;
            }
            edgeSwept[eIdx] = AABBBox{eLo, eHi, eIdx};
        }
        std::sort(edgeSwept.begin(), edgeSwept.end(),
                  [](const AABBBox& A, const AABBBox& B) { return A.lo.x < B.lo.x; });

        for (int i = 0; i < nE; ++i) {
            const AABBBox& bi = edgeSwept[i];
            const EdgePair& ea = state.edges[bi.id];
            for (int j = i + 1; j < nE; ++j) {
                const AABBBox& bj = edgeSwept[j];
                if (bj.lo.x > bi.hi.x) break;
                if (bi.lo.y > bj.hi.y || bi.hi.y < bj.lo.y) continue;
                if (bi.lo.z > bj.hi.z || bi.hi.z < bj.lo.z) continue;
                const EdgePair& eb = state.edges[bj.id];
                if (ea.u == eb.u || ea.u == eb.v || ea.v == eb.u || ea.v == eb.v) continue;
                const Vec3 pos[4] = {x[ea.u], x[ea.v], x[eb.u], x[eb.v]};
                const Vec3 disp[4] = {p[ea.u], p[ea.v], p[eb.u], p[eb.v]};
                alpha = std::min(alpha, accdEE(pos, disp));
            }
        }
    }

    return std::max(alpha, 1e-6);
}

std::vector<EdgePair> BarrierEnergy::collectDynamicCouplings(const ClothState& state,
                                                             const std::vector<Vec3>& x) {
    std::vector<EdgePair> out;
    if (!state.enableSelfCollision || state.selfDHat <= 0.0) return out;
    const double sdHat = state.selfDHat;
    const double ssHat = sdHat * sdHat;

    forEachSelfPTExactSAP(state, x, sdHat, [&](int p, int fIdx) {
        const TriFace& tri = state.faces[fIdx];
        const PTDistanceInfo info = computePTDistance(x[p], x[tri.v[0]], x[tri.v[1]], x[tri.v[2]]);
        if (info.distSq < ssHat) {
            for (int k = 0; k < 3; ++k) {
                out.push_back(EdgePair{p, tri.v[k]});
            }
        }
    });

    forEachSelfEEExactSAP(state, x, sdHat, [&](int eAIdx, int eBIdx) {
        const EdgePair& ea = state.edges[eAIdx];
        const EdgePair& eb = state.edges[eBIdx];
        const EEDistanceInfo info = computeEEDistance(x[ea.u], x[ea.v], x[eb.u], x[eb.v]);
        if (info.distSq < ssHat) {
            out.push_back(EdgePair{ea.u, eb.u});
            out.push_back(EdgePair{ea.u, eb.v});
            out.push_back(EdgePair{ea.v, eb.u});
            out.push_back(EdgePair{ea.v, eb.v});
        }
    });

    return out;
}

void BarrierEnergy::updateFrictionContacts(ClothState& state, const std::vector<Vec3>& x) {
    state.frictionContacts.clear();
    if (state.muFriction <= 0.0 || state.kappa <= 0.0) return;

    const int nV = state.numVertices;
    const double dHat = std::max(state.dHat, 1e-8);
    const double sHat = dHat * dHat;

    auto makeTangentFrame = [](const Vec3& nHat, Vec3& t0, Vec3& t1) {
        const Vec3 seed = (std::abs(nHat.x) < 0.8) ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        t0 = cross(nHat, seed);
        const double len = t0.norm();
        if (len > 1e-12) {
            t0 = t0 / len;
        } else {
            t0 = Vec3{1.0, 0.0, 0.0};
        }
        t1 = cross(nHat, t0);
    };

    if (state.hasFloor) {
        for (int i = 0; i < nV; ++i) {
            const double d = x[i].y - state.floorY;
            if (d > 0.0 && d < dHat) {
                const double lambda = -state.kappa * state.nodalAreas[i] * barrierLinearDeriv(d, dHat);
                if (lambda > 0.0) {
                    FrictionContact fc;
                    fc.vertex = i;
                    fc.t0 = Vec3{1.0, 0.0, 0.0};
                    fc.t1 = Vec3{0.0, 0.0, 1.0};
                    fc.refPos = x[i];
                    fc.normalForce = lambda;
                    state.frictionContacts.push_back(fc);
                }
            }
        }
    }

    if (state.cube.enabled) {
        for (int i = 0; i < nV; ++i) {
            const BoxDistResult bd = evalBoxDistance(x[i], state.cube);
            if (bd.dist > 0.0 && bd.dist < dHat) {
                const double lambda = -state.kappa * state.nodalAreas[i] * barrierLinearDeriv(bd.dist, dHat);
                if (lambda > 0.0) {
                    FrictionContact fc;
                    fc.vertex = i;
                    makeTangentFrame(bd.normal, fc.t0, fc.t1);
                    fc.refPos = x[i];
                    fc.normalForce = lambda;
                    state.frictionContacts.push_back(fc);
                }
            }
        }

        // Also capture cube-corner PT friction on triangle vertices when draping over cube edges/corners.
        std::array<Vec3, 8> corners;
        std::array<std::pair<int, int>, 12> cubeEdges;
        buildCubeCornersAndEdges(state.cube, corners, cubeEdges);
        const Vec3 padV{dHat, dHat, dHat};
        const Vec3 cLo = state.cube.center - state.cube.halfExtents - padV;
        const Vec3 cHi = state.cube.center + state.cube.halfExtents + padV;

        for (const auto& tri : state.faces) {
            const Vec3& a = x[tri.v[0]];
            const Vec3& b = x[tri.v[1]];
            const Vec3& c = x[tri.v[2]];
            const Vec3 tLo{std::min({a.x, b.x, c.x}), std::min({a.y, b.y, c.y}), std::min({a.z, b.z, c.z})};
            const Vec3 tHi{std::max({a.x, b.x, c.x}), std::max({a.y, b.y, c.y}), std::max({a.z, b.z, c.z})};
            if (!aabbOverlap(tLo, tHi, cLo, cHi)) continue;

            const double w = state.kappa * (tri.restArea / 3.0);
            for (const Vec3& corner : corners) {
                const PTDistanceInfo info = computePTDistance(corner, a, b, c);
                if (info.distSq > 1e-18 && info.distSq < sHat) {
                    const double dist = std::sqrt(info.distSq);
                    const double lambda = -2.0 * dist * w * barrierSquaredDeriv(info.distSq, sHat);
                    if (lambda > 0.0) {
                        const Vec3 nHat = info.diff * (-1.0 / dist);
                        Vec3 t0, t1;
                        makeTangentFrame(nHat, t0, t1);
                        for (int k = 0; k < 3; ++k) {
                            if (info.bary[k] <= 1e-6) continue;
                            FrictionContact fc;
                            fc.vertex = tri.v[k];
                            fc.t0 = t0;
                            fc.t1 = t1;
                            fc.refPos = x[tri.v[k]];
                            fc.normalForce = lambda * info.bary[k];
                            state.frictionContacts.push_back(fc);
                        }
                    }
                }
            }
        }
    }
}

} // namespace cloth
