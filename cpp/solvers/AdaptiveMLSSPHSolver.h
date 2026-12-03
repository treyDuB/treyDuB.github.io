#pragma once
#include "VolumeSplatter.h"
#include "WaveWallUtils.h"
#include <vector>

class AdaptiveMLSSPHSolver {
public:
    int numParticles = 0;
    std::vector<float> positions;   // Packed [x0, y0, z0, ...]
    std::vector<float> velocities;  // Packed [vx0, vy0, vz0, ...]
    std::vector<float> densities;
    std::vector<float> jPrev;       // Clamped J_i^n = min(restDensity / rho_i^n, 1.0)
    std::vector<float> hAdaptive;   // Per-particle adaptive support radius h_i
    std::vector<float> defGrad;     // Packed 3x3 deformation gradient F_i [9 floats/particle]
    std::vector<float> invDefGrad;  // Packed 3x3 inverse deformation gradient F_i^-1
    std::vector<float> foamAttr;    // Per-particle strain-rate + vorticity magnitude
    float deformRelaxation = 0.08f; // Viscoplastic relaxation rate toward isotropic J^(1/3)*I
    sph_volume::VolumeGrid volumeGrid;
    std::vector<float> gpuSplatData;
    sph_wall::WaveWallState waveWall;

    // Adaptive K-NN & MLS parameters
    bool useAdaptiveRadius = true;  // True: adaptive K-NN h_i; False: fixed radius hbar
    int kNeighbors = 12;            // Target K nearest neighbors per particle
    float hMin = 0.06f;             // Minimum support radius (1.2 * spacing)
    float hMax = 0.14f;             // Maximum support radius (2.8 * spacing)
    float hbar = 0.10f;             // Fixed SPH radius for density pass / fixed-radius MLS (2.0 * spacing)

    // Sim-defined parameters
    float restDensity = 1000.0f;    // Water rest density (rho_0)
    float spacing = 0.05f;          // Initial particle spacing
    float kI = 300000.0f;           // Incompressibility bulk modulus (Pa)
    float viscosity = 0.0001f;      // Implicit viscosity coefficient (nu)
    float gravityY = -9.81f;
    float boundsHalfX = 0.5f;       // Tank half-width [-0.5, 0.5]
    float boundsHalfY = 0.5f;       // Tank half-height [-0.5, 0.5]
    float boundsHalfZ = 0.25f;      // Tank half-depth [-0.25, 0.25]

    // Log-barrier wall parameters
    float wallDHat = 0.024f;        // Barrier activation distance
    float wallKappa = 1.0f;         // Barrier stiffness

    // Pairwise short-range MLS-weighted repulsion parameters
    float repDHat = 0.04f;          // Repulsion activation distance (0.8 * spacing < spacing)
    float kRep = 50000.0f;          // Pairwise repulsion stiffness (Pa)

    // Initialization-defined parameters
    float mass = 0.0f;              // mass = restDensity * spacing^3
    float restVolume = 0.0f;        // V_0 = spacing^3

    AdaptiveMLSSPHSolver();
    int getParticleCount() const { return numParticles; }
    float getSpacing() const { return spacing; }

    void resetDamBreak();
    void step(float dt, int substeps);
    void applyMouseForce(float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float vx, float vy, float vz);
    void computeVolumeGrid(int nx, int ny, int nz, float radiusScale);
    void computeSplatBuffer(float radiusScale);
    void setWaveWall(bool enabled, float frequency, float distance) {
        waveWall.setParams(enabled, frequency, distance);
    }
    float getRightWallX() const { return waveWall.rightBoundX; }
    float getVolumeMaxX() const { return waveWall.getVolumeMaxX(boundsHalfX); }

private:
    struct NeighborCand {
        float r2;
        int id;
    };

    int nPad = 0;

    struct alignas(16) EdgeD {
        float dx, dy, dz;
        int j;
    };
    struct alignas(16) EdgeDT {
        float dtx, dty, dtz;
        int j;
    };
    struct alignas(16) Q4 {
        float x, y, z, pad;
    };
    struct alignas(32) WS8 {
        float w, s0, s1, s2, s3, s4, s5, pad;
    };

    // CSR neighbor graph (packed sequential streams + cache-aligned indirect gather)
    std::vector<int> adjOffsets;
    std::vector<int> adjIds;
    std::vector<EdgeD> edgesD;
    std::vector<EdgeDT> edgesDT;
    mutable std::vector<Q4> q4Buf;
    mutable std::vector<WS8> wsBuf;
    std::vector<int> candOffsets;
    std::vector<NeighborCand> candAll;

    // SoA particle buffers (all sized to nPad)
    std::vector<float> selfDX, selfDY, selfDZ;
    std::vector<float> posX, posY, posZ;
    std::vector<float> xPrevX, xPrevY, xPrevZ;
    std::vector<float> xHatX, xHatY, xHatZ;
    std::vector<float> xTrialX, xTrialY, xTrialZ;
    std::vector<float> gradX, gradY, gradZ;
    std::vector<float> stepDirX, stepDirY, stepDirZ;
    std::vector<float> staticDiagHX, staticDiagHY, staticDiagHZ;
    std::vector<float> wallMassDiagX, wallMassDiagY, wallMassDiagZ;
    std::vector<float> diagHX, diagHY, diagHZ;

    struct ActiveRepPair {
        int i, j;
        float ux, uy, uz;
    };
    std::vector<ActiveRepPair> activeRepPairs;
    std::vector<float> pcgRX, pcgRY, pcgRZ;
    std::vector<float> pcgZX, pcgZY, pcgZZ;
    std::vector<float> pcgPX, pcgPY, pcgPZ;
    std::vector<float> pcgApX, pcgApY, pcgApZ;
    std::vector<float> jCurr;

    // Reorder scratch & spatial hash grid buffers
    std::vector<float> tmpXPrevX, tmpXPrevY, tmpXPrevZ;
    std::vector<float> tmpXHatX, tmpXHatY, tmpXHatZ;
    std::vector<float> tmpJPrev;
    std::vector<float> tmpDefGrad;
    std::vector<int> cellCount;
    std::vector<int> particleCell;
    std::vector<int> cellStart;
    std::vector<int> cellCursor;
    std::vector<int> sortedParticles;

    // Per-particle MLS local scratch buffers (float32 for 4-wide SIMD)
    std::vector<float> localP;      // 4 floats per neighbor [p0, p1, p2, p3]
    std::vector<float> localW;
    std::vector<float> localDWx, localDWy, localDWz;

    void buildNeighborGraphAndPrecompute(float dt);
    float evaluateEnergyAndGrad(float dt, bool computeGrad,
                                const std::vector<float>& xX,
                                const std::vector<float>& xY,
                                const std::vector<float>& xZ);
    void multiplyHessian(float dt,
                         const std::vector<float>& qX,
                         const std::vector<float>& qY,
                         const std::vector<float>& qZ,
                         std::vector<float>& outX,
                         std::vector<float>& outY,
                         std::vector<float>& outZ) const;
    int solvePCG(float dt);
};
