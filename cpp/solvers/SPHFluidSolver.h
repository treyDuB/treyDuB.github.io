#ifndef DEDDB2A5_3686_467F_BB4C_B320274A1430
#define DEDDB2A5_3686_467F_BB4C_B320274A1430
#pragma once
#include "VolumeSplatter.h"
#include "WaveWallUtils.h"
#include <vector>

class SPHFluidSolver {
public:
    int numParticles;
    std::vector<float> positions;   // Packed [x0, y0, z0, ...]
    std::vector<float> velocities;  // Packed [vx0, vy0, vz0, ...]
    std::vector<float> forces;      // Packed [fx0, fy0, fz0, ...]
    std::vector<float> densities;
    std::vector<float> pressures;
    std::vector<float> jApprox;     // restDensity / density_i
    std::vector<float> defGrad;     // Packed 3x3 deformation gradient F_i
    std::vector<float> invDefGrad;  // Packed 3x3 inverse deformation gradient F_i^-1
    std::vector<float> foamAttr;    // Per-particle strain-rate + vorticity magnitude
    float deformRelaxation = 0.08f;
    sph_volume::VolumeGrid volumeGrid;
    std::vector<float> gpuSplatData;
    sph_wall::WaveWallState waveWall;

    // Sim-defined parameters
    float h = 0.095f;               // Support radius
    float restDensity = 1000.0f;    // Water rest density
    float spacing = 0.05f;          // Initial particle spacing
    float gasConstant = 10.0f;      // Stiffness (Tait/ideal gas EOS)
    float viscosity = 0.08f;        // Dynamic viscosity
    float gravityY = -9.81f;
    float boundsHalfX = 0.5f;       // Tank half-width [-0.5, 0.5] (1.0 wide)
    float boundsHalfY = 0.5f;       // Tank half-height [-0.5, 0.5] (1.0 tall)
    float boundsHalfZ = 0.25f;      // Tank half-depth [-0.25, 0.25] (0.5 deep)

    // Initialization-defined parameters
    float mass = 0.0f;              // Computed from restDensity * spacing^3

    SPHFluidSolver();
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
};

#endif /* DEDDB2A5_3686_467F_BB4C_B320274A1430 */
