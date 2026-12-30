#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cloth {

struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;

    Vec3() = default;
    Vec3(double x_, double y_, double z_) : x(x_), y(y_), z(z_) {}

    double& operator[](int i) { return (&x)[i]; }
    double operator[](int i) const { return (&x)[i]; }

    Vec3 operator+(const Vec3& o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator-() const { return {-x, -y, -z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
    Vec3 operator/(double s) const { return {x / s, y / s, z / s}; }

    Vec3& operator+=(const Vec3& o) {
        x += o.x;
        y += o.y;
        z += o.z;
        return *this;
    }
    Vec3& operator-=(const Vec3& o) {
        x -= o.x;
        y -= o.y;
        z -= o.z;
        return *this;
    }
    Vec3& operator*=(double s) {
        x *= s;
        y *= s;
        z *= s;
        return *this;
    }

    double normSq() const { return x * x + y * y + z * z; }
    double norm() const { return std::sqrt(normSq()); }
    double maxAbs() const {
        return std::max({std::abs(x), std::abs(y), std::abs(z)});
    }
};

inline Vec3 operator*(double s, const Vec3& v) { return v * s; }

inline double dot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

struct Mat3 {
    double m[3][3] = {
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0},
        {0.0, 0.0, 0.0}
    };

    static Mat3 zero() { return Mat3{}; }

    static Mat3 identity() {
        Mat3 r;
        r.m[0][0] = 1.0;
        r.m[1][1] = 1.0;
        r.m[2][2] = 1.0;
        return r;
    }

    static Mat3 diag(double d0, double d1, double d2) {
        Mat3 r;
        r.m[0][0] = d0;
        r.m[1][1] = d1;
        r.m[2][2] = d2;
        return r;
    }

    static Mat3 outer(const Vec3& a, const Vec3& b) {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = a[i] * b[j];
        return r;
    }

    Mat3 operator+(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }

    Mat3 operator-(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] - o.m[i][j];
        return r;
    }

    Mat3 operator*(double s) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[i][j] * s;
        return r;
    }

    Mat3& operator+=(const Mat3& o) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                m[i][j] += o.m[i][j];
        return *this;
    }

    Vec3 operator*(const Vec3& v) const {
        return {
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z
        };
    }

    Mat3 operator*(const Mat3& o) const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                for (int k = 0; k < 3; ++k)
                    r.m[i][j] += m[i][k] * o.m[k][j];
        return r;
    }

    Mat3 transpose() const {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                r.m[i][j] = m[j][i];
        return r;
    }

    bool invert(Mat3& out, double eps = 1e-12) const {
        double c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
        double c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
        double c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
        double det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
        if (std::abs(det) < eps) {
            return false;
        }
        double invDet = 1.0 / det;
        out.m[0][0] = c00 * invDet;
        out.m[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * invDet;
        out.m[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * invDet;
        out.m[1][0] = c01 * invDet;
        out.m[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * invDet;
        out.m[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * invDet;
        out.m[2][0] = c02 * invDet;
        out.m[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * invDet;
        out.m[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * invDet;
        return true;
    }
};

struct TriFace {
    int v[3] = {0, 0, 0};
    double restArea = 0.0;
    // Inverse of 2x2 rest-space material coordinates Dm^-1 (row-major)
    double dmInv[2][2] = {{1.0, 0.0}, {0.0, 1.0}};
};

struct EdgePair {
    int u = 0;
    int v = 0;
};

// 4-vertex stencil matching phyverse dihedral_angle.h:
//   v0 = opp0 (tri 1 opposite), v1 = edge start, v2 = edge end, v3 = opp1 (tri 2 opposite)
struct HingeStencil {
    int v[4] = {0, 0, 0, 0};
    double restAngle = 0.0;
    double restEdgeLen = 0.0;
    double restH = 0.0; // (|n1| + |n2|) / (6 * restEdgeLen)
};

struct DBCConstraint {
    int vertex = 0;
    Vec3 target{0.0, 0.0, 0.0};
};

struct CubeCollider {
    bool enabled = false;
    Vec3 center{0.0, -0.25, 0.15};
    Vec3 halfExtents{0.25, 0.25, 0.25};
};

// Lagged IPC tangential friction stencil at a vertex (frozen normal force & tangent frame).
struct FrictionContact {
    int vertex = 0;
    Vec3 t0{1.0, 0.0, 0.0};
    Vec3 t1{0.0, 0.0, 1.0};
    Vec3 refPos{0.0, 0.0, 0.0};
    double normalForce = 0.0; // lambda_k >= 0 (Newtons)
};

enum class SceneId : int {
    HangingCloth = 0,
    ClothTossFlat = 1,
    ClothTossCube = 2,
    ClothTwist = 3,
};

struct SolverStats {
    int stepCount = 0;
    int newtonIters = 0;
    int lineSearchSteps = 0;
    int pcgIters = 0;
    double residual = 0.0;
    double totalEnergy = 0.0;
    double energyInertia = 0.0;
    double energyGravity = 0.0;
    double energyDBC = 0.0;
    double energyMembrane = 0.0;
    double energyBending = 0.0;
    double energyWind = 0.0;
    double energyBarrier = 0.0;
    double energyFriction = 0.0;
};

struct ClothState {
    SceneId sceneId = SceneId::HangingCloth;
    int nSeg = 20;
    int numVertices = 0;

    // Nodal kinematics
    std::vector<Vec3> restPositions; // X (material rest shape)
    std::vector<Vec3> positions;     // x^k (current positions)
    std::vector<Vec3> prevPositions; // x^{k-1}
    std::vector<Vec3> velocities;    // v^k
    std::vector<Vec3> initVelocities;// initial v^0 (used for toss scenes & PD reset)
    Vec3 initialVelocity{0.0, 0.0, 0.0};
    std::vector<Vec3> tildeX;        // x^k + h * v^k (inertial predictor)
    std::vector<double> nodalAreas;
    std::vector<double> nodalMasses;

    // Topology
    std::vector<TriFace> faces;
    std::vector<EdgePair> edges;
    std::vector<HingeStencil> hinges;

    // Dirichlet boundary conditions (pinned vertices)
    std::vector<DBCConstraint> dbcs;
    std::vector<uint8_t> pinnedMask; // 1 if vertex is pinned
    std::vector<uint8_t> dbcSatisfied;
    double kDBC = 1e6;

    // Material parameters (defaults match thesis Hanging Cloth)
    double density = 4.72e3;
    double thickness = 3.18e-2;
    double membraneStretch = 1e4;
    double membraneCompress = 1e2;
    double bendingStiffness = 1e1;
    double nuBending = 0.243;

    // Contact / IPC parameters (Phase 4)
    bool hasFloor = false;
    double floorY = -0.5;
    double dHat = 0.008;
    double selfDHat = 0.004;
    double kappa = 2e5;
    double muFriction = 0.35;
    double epsVFriction = 0.02;
    bool enableSelfCollision = false;
    CubeCollider cube;
    std::vector<FrictionContact> frictionContacts;

    // External forces
    Vec3 gravity{0.0, -9.81, 0.0};
    int windType = 1; // 0 = off, 1 = constant, 2 = sinusoidal
    Vec3 windDir{0.0, 1.0, 5.0};
    Vec3 currentWind{0.0, 0.0, 0.0};
    double windOmega = 2.0;
    double windPhi = 0.0;

    // Integration & Newton settings
    double dt = 0.02;
    double elapsedTime = 0.0;
    double newtonTol = 1e-3;
    int maxNewtonIters = 50;
    double pcgTol = 1e-6;
    int maxPcgIters = 500;

    // Twist scene parameters
    double twistRate = 1.5;     // rad/s per end (opposite ends rotate +/- twistRate * t)
    double twistMaxAngle = 3.14159265358979323846; // max rad per end (pi => 360 deg relative)
    double twistCenterY = 0.35; // centerline height around X-axis

    // Inverse target preview (Phase 3)
    double targetAngleDeg = 40.0;
    std::vector<int> targetIndices;
    std::vector<Vec3> targetPositions;
};

} // namespace cloth
