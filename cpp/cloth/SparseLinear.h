#pragma once

#include "ClothTypes.h"
#include <cstdint>
#include <vector>

namespace cloth {

// Sparse prolongation operator P (numFineNodes x numCoarseNodes) storing scalar nodal weights.
// Applied identically across (x, y, z) DOFs: P_dof = P_node \otimes I_3.
struct ProlongationMatrix {
    struct Triplet {
        int coarseNode = 0;
        int fineNode = 0;
        double weight = 0.0;
    };

    struct ParentRef {
        int coarseNode = 0;
        double weight = 0.0;
    };

    int numCoarseNodes = 0;
    int numFineNodes = 0;
    std::vector<Triplet> triplets;

    // CSR-like reverse lookup: for each fine node f, parents in [fineRowPtr[f], fineRowPtr[f+1]).
    std::vector<int> fineRowPtr;
    std::vector<ParentRef> fineParents;

    void buildLookup();

    // xFine = P * xCoarse
    void apply(const std::vector<Vec3>& xCoarse, std::vector<Vec3>& xFine) const;

    // gCoarse += P^T * gFine
    void applyTransposeAccum(const std::vector<Vec3>& gFine, std::vector<Vec3>& gCoarse) const;
};

// 3x3 block Compressed Sparse Row (CSR) matrix for 3D cloth Newton & sensitivity solves.
class BlockCSRMatrix {
public:
    int numNodes = 0;
    std::vector<int> rowPtr;
    std::vector<int> colIdx;
    std::vector<int> diagIdx;
    std::vector<Mat3> values;

    void initSparsity(int nNodes, const std::vector<EdgePair>& couplings);
    void initProxySparsity(const ProlongationMatrix& P, const BlockCSRMatrix& hFine,
                           const std::vector<EdgePair>& extraCoarseCouplings);
    void zero();

    void addDiagonal(int node, const Mat3& block);
    void addBlock(int rowNode, int colNode, const Mat3& block);

    // Scatters a dense local stencil Hessian of size (count x count) of 3x3 blocks.
    // localBlocks is indexed as localBlocks[a * count + b].
    void addLocalHessian(const int* nodes, int count, const Mat3* localBlocks);

    // Enforces hard Dirichlet boundary conditions on pinned nodes:
    // zeros pinned rows/columns, sets diagonal block to I_3, and zeros rhs[i].
    void applyDBCProjection(const std::vector<uint8_t>& pinnedMask, std::vector<Vec3>& rhs);

    void multiply(const std::vector<Vec3>& x, std::vector<Vec3>& y) const;

    // Accumulates P^T * hFine * P into an already-allocated hCoarse matrix.
    static void tripleProductAccum(const ProlongationMatrix& P, const BlockCSRMatrix& hFine,
                                   BlockCSRMatrix& hCoarse);

    // Convenience allocating version: returns P^T * hFine * P.
    static BlockCSRMatrix tripleProduct(const ProlongationMatrix& P, const BlockCSRMatrix& hFine);
};

// 3x3 Block-Jacobi Preconditioned Conjugate Gradient solver for A * x = b.
// Returns iteration count.
int solvePCG(const BlockCSRMatrix& A, const std::vector<Vec3>& b, std::vector<Vec3>& x,
             double relTol = 1e-6, int maxIters = 500, double* outRelResidual = nullptr);

} // namespace cloth
