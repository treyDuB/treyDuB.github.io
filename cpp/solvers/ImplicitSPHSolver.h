#pragma once
#include <vector>

class ImplicitSPHSolver {
public:
    int numParticles = 0;
    std::vector<float> positions;   // Packed [x0, y0, z0, ...]
    std::vector<float> velocities;  // Packed [vx0, vy0, vz0, ...]
    std::vector<float> densities;
    std::vector<float> jPrev;       // Clamped J_i^n = min(restDensity / rho_i^n, 1.0)

    // Sim-defined parameters
    float hbar = 0.10f;             // SPH support radius (2.0 * spacing)
    float restDensity = 1000.0f;    // Water rest density (rho_0)
    float spacing = 0.05f;          // Initial particle spacing
    float kI = 300000.0f;           // Incompressibility bulk modulus (Pa)
    float viscosity = 0.0001f;      // Implicit viscosity coefficient (nu)
    float gravityY = -9.81f;
    float boundsHalfX = 0.5f;       // Tank half-width [-0.5, 0.5]
    float boundsHalfY = 0.5f;       // Tank half-height [-0.5, 0.5]
    float boundsHalfZ = 0.25f;      // Tank half-depth [-0.25, 0.25]

    // Log-barrier wall parameters
    float wallDHat = 0.024f;        // Barrier activation distance (< 0.5 * spacing so initial grid starts barrier-free)
    float wallKappa = 1.0f;         // Barrier stiffness

    // Pairwise short-range repulsion parameters
    float repDHat = 0.04f;          // Repulsion activation distance (0.8 * spacing < spacing)
    float kRep = 50000.0f;          // Pairwise repulsion stiffness (Pa)

    // Initialization-defined parameters
    float mass = 0.0f;              // mass = restDensity * spacing^3
    float restVolume = 0.0f;        // V_0 = spacing^3

    ImplicitSPHSolver();
    int getParticleCount() const { return numParticles; }
    float getSpacing() const { return spacing; }

    void resetDamBreak();
    void step(float dt, int substeps);
    void applyMouseForce(float ox, float oy, float oz,
                         float dx, float dy, float dz,
                         float vx, float vy, float vz);

private:
    // Reusable scratch buffers for neighbor graph and Newton / PCG solve
    std::vector<int> adjOffsets;
    std::vector<int> adjIds;
    std::vector<float> adjD;        // 3 floats per directed pair (d_ij)
    std::vector<float> adjV;        // 6 floats per directed pair (symmetric 3x3 V_ij)
    std::vector<float> selfD;       // 3 floats per particle (d_ii)

    std::vector<float> xPrev;
    std::vector<float> xHat;
    std::vector<float> jCurr;
    std::vector<float> grad;
    std::vector<float> stepDir;
    std::vector<float> diagH;
    std::vector<float> pcgR;
    std::vector<float> pcgZ;
    std::vector<float> pcgP;
    std::vector<float> pcgAp;
    std::vector<float> xTrial;
    std::vector<int> cellCount;
    std::vector<int> particleCell;
    std::vector<int> cellStart;
    std::vector<int> cellCursor;
    std::vector<int> sortedParticles;

    void buildNeighborGraphAndPrecompute(float dt);
    float evaluateEnergyAndGrad(float dt, bool computeGrad, const std::vector<float>& x, std::vector<float>& outGrad);
    void multiplyHessian(float dt, const std::vector<float>& q, std::vector<float>& outHq) const;
    int solvePCG(float dt);
};
