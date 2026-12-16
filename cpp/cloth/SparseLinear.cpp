#include "SparseLinear.h"

#include <algorithm>
#include <cmath>

namespace cloth {

void ProlongationMatrix::buildLookup() {
    fineRowPtr.assign(numFineNodes + 1, 0);
    fineParents.clear();
    if (numFineNodes <= 0) return;

    std::vector<std::vector<ParentRef>> rows(numFineNodes);
    for (const auto& t : triplets) {
        if (t.fineNode < 0 || t.fineNode >= numFineNodes) continue;
        if (t.coarseNode < 0 || t.coarseNode >= numCoarseNodes) continue;
        rows[t.fineNode].push_back(ParentRef{t.coarseNode, t.weight});
    }

    for (int f = 0; f < numFineNodes; ++f) {
        fineRowPtr[f] = static_cast<int>(fineParents.size());
        for (const auto& ref : rows[f]) {
            fineParents.push_back(ref);
        }
    }
    fineRowPtr[numFineNodes] = static_cast<int>(fineParents.size());
}

void ProlongationMatrix::apply(const std::vector<Vec3>& xCoarse, std::vector<Vec3>& xFine) const {
    xFine.assign(numFineNodes, Vec3{0.0, 0.0, 0.0});
    if (!fineRowPtr.empty() && static_cast<int>(fineRowPtr.size()) == numFineNodes + 1) {
        for (int f = 0; f < numFineNodes; ++f) {
            Vec3 acc{0.0, 0.0, 0.0};
            for (int p = fineRowPtr[f]; p < fineRowPtr[f + 1]; ++p) {
                const auto& ref = fineParents[p];
                acc += ref.weight * xCoarse[ref.coarseNode];
            }
            xFine[f] = acc;
        }
        return;
    }

    for (const auto& t : triplets) {
        xFine[t.fineNode] += t.weight * xCoarse[t.coarseNode];
    }
}

void ProlongationMatrix::applyTransposeAccum(const std::vector<Vec3>& gFine,
                                             std::vector<Vec3>& gCoarse) const {
    if (static_cast<int>(gCoarse.size()) < numCoarseNodes) {
        gCoarse.resize(numCoarseNodes, Vec3{0.0, 0.0, 0.0});
    }
    for (const auto& t : triplets) {
        gCoarse[t.coarseNode] += t.weight * gFine[t.fineNode];
    }
}

void BlockCSRMatrix::initSparsity(int nNodes, const std::vector<EdgePair>& couplings) {
    numNodes = nNodes;
    std::vector<std::vector<int>> adj(numNodes);
    for (int i = 0; i < numNodes; ++i) {
        adj[i].push_back(i);
    }
    for (const auto& e : couplings) {
        if (e.u < 0 || e.u >= numNodes || e.v < 0 || e.v >= numNodes) continue;
        adj[e.u].push_back(e.v);
        if (e.u != e.v) {
            adj[e.v].push_back(e.u);
        }
    }

    rowPtr.assign(numNodes + 1, 0);
    colIdx.clear();
    diagIdx.assign(numNodes, -1);

    for (int i = 0; i < numNodes; ++i) {
        auto& row = adj[i];
        std::sort(row.begin(), row.end());
        row.erase(std::unique(row.begin(), row.end()), row.end());
        rowPtr[i] = static_cast<int>(colIdx.size());
        for (int c : row) {
            if (c == i) {
                diagIdx[i] = static_cast<int>(colIdx.size());
            }
            colIdx.push_back(c);
        }
    }
    rowPtr[numNodes] = static_cast<int>(colIdx.size());
    values.assign(colIdx.size(), Mat3::zero());
}

void BlockCSRMatrix::initProxySparsity(const ProlongationMatrix& P, const BlockCSRMatrix& hFine,
                                       const std::vector<EdgePair>& extraCoarseCouplings) {
    std::vector<EdgePair> couplings = extraCoarseCouplings;
    for (int iFine = 0; iFine < hFine.numNodes; ++iFine) {
        if (iFine >= P.numFineNodes) break;
        const int iStart = P.fineRowPtr[iFine];
        const int iEnd = P.fineRowPtr[iFine + 1];
        for (int idx = hFine.rowPtr[iFine]; idx < hFine.rowPtr[iFine + 1]; ++idx) {
            int jFine = hFine.colIdx[idx];
            if (jFine >= P.numFineNodes) continue;
            const int jStart = P.fineRowPtr[jFine];
            const int jEnd = P.fineRowPtr[jFine + 1];
            for (int ip = iStart; ip < iEnd; ++ip) {
                for (int jp = jStart; jp < jEnd; ++jp) {
                    int a = P.fineParents[ip].coarseNode;
                    int b = P.fineParents[jp].coarseNode;
                    if (a != b) {
                        couplings.push_back(EdgePair{a, b});
                    }
                }
            }
        }
    }
    initSparsity(P.numCoarseNodes, couplings);
}

void BlockCSRMatrix::zero() {
    std::fill(values.begin(), values.end(), Mat3::zero());
}

void BlockCSRMatrix::addDiagonal(int node, const Mat3& block) {
    if (node < 0 || node >= numNodes) return;
    values[diagIdx[node]] += block;
}

void BlockCSRMatrix::addBlock(int rowNode, int colNode, const Mat3& block) {
    if (rowNode < 0 || rowNode >= numNodes || colNode < 0 || colNode >= numNodes) return;
    if (rowNode == colNode) {
        values[diagIdx[rowNode]] += block;
        return;
    }
    auto begin = colIdx.begin() + rowPtr[rowNode];
    auto end = colIdx.begin() + rowPtr[rowNode + 1];
    auto it = std::lower_bound(begin, end, colNode);
    if (it != end && *it == colNode) {
        int idx = static_cast<int>(it - colIdx.begin());
        values[idx] += block;
    }
}

void BlockCSRMatrix::addLocalHessian(const int* nodes, int count, const Mat3* localBlocks) {
    for (int a = 0; a < count; ++a) {
        for (int b = 0; b < count; ++b) {
            addBlock(nodes[a], nodes[b], localBlocks[a * count + b]);
        }
    }
}

void BlockCSRMatrix::applyDBCProjection(const std::vector<uint8_t>& pinnedMask,
                                        std::vector<Vec3>& rhs) {
    if (static_cast<int>(pinnedMask.size()) != numNodes) return;
    for (int i = 0; i < numNodes; ++i) {
        bool rowPinned = pinnedMask[i] != 0;
        if (rowPinned && i < static_cast<int>(rhs.size())) {
            rhs[i] = Vec3{0.0, 0.0, 0.0};
        }
        for (int idx = rowPtr[i]; idx < rowPtr[i + 1]; ++idx) {
            int j = colIdx[idx];
            bool colPinned = pinnedMask[j] != 0;
            if (rowPinned || colPinned) {
                values[idx] = (i == j) ? Mat3::identity() : Mat3::zero();
            }
        }
    }
}

void BlockCSRMatrix::multiply(const std::vector<Vec3>& x, std::vector<Vec3>& y) const {
    y.assign(numNodes, Vec3{0.0, 0.0, 0.0});
    for (int i = 0; i < numNodes; ++i) {
        Vec3 sum{0.0, 0.0, 0.0};
        for (int idx = rowPtr[i]; idx < rowPtr[i + 1]; ++idx) {
            sum += values[idx] * x[colIdx[idx]];
        }
        y[i] = sum;
    }
}

void BlockCSRMatrix::tripleProductAccum(const ProlongationMatrix& P, const BlockCSRMatrix& hFine,
                                          BlockCSRMatrix& hCoarse) {
    for (int iFine = 0; iFine < hFine.numNodes; ++iFine) {
        if (iFine >= P.numFineNodes) break;
        const int iStart = P.fineRowPtr[iFine];
        const int iEnd = P.fineRowPtr[iFine + 1];
        for (int idx = hFine.rowPtr[iFine]; idx < hFine.rowPtr[iFine + 1]; ++idx) {
            int jFine = hFine.colIdx[idx];
            if (jFine >= P.numFineNodes) continue;
            const Mat3& B = hFine.values[idx];
            const int jStart = P.fineRowPtr[jFine];
            const int jEnd = P.fineRowPtr[jFine + 1];
            for (int ip = iStart; ip < iEnd; ++ip) {
                int a = P.fineParents[ip].coarseNode;
                double wA = P.fineParents[ip].weight;
                for (int jp = jStart; jp < jEnd; ++jp) {
                    int b = P.fineParents[jp].coarseNode;
                    double wAB = wA * P.fineParents[jp].weight;
                    hCoarse.addBlock(a, b, B * wAB);
                }
            }
        }
    }
}

BlockCSRMatrix BlockCSRMatrix::tripleProduct(const ProlongationMatrix& P,
                                             const BlockCSRMatrix& hFine) {
    BlockCSRMatrix coarse;
    coarse.initProxySparsity(P, hFine, {});
    tripleProductAccum(P, hFine, coarse);
    return coarse;
}

namespace {

double vecDot(const std::vector<Vec3>& a, const std::vector<Vec3>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        s += dot(a[i], b[i]);
    }
    return s;
}

} // namespace

int solvePCG(const BlockCSRMatrix& A, const std::vector<Vec3>& b, std::vector<Vec3>& x,
             double relTol, int maxIters, double* outRelResidual) {
    const int n = A.numNodes;
    x.assign(n, Vec3{0.0, 0.0, 0.0});
    if (n == 0) {
        if (outRelResidual) *outRelResidual = 0.0;
        return 0;
    }

    double bNormSq = vecDot(b, b);
    if (bNormSq <= 1e-30 || !std::isfinite(bNormSq)) {
        if (outRelResidual) *outRelResidual = 0.0;
        return 0;
    }

    // Build 3x3 block-Jacobi inverse diagonal preconditioner.
    std::vector<Mat3> invDiag(n, Mat3::identity());
    for (int i = 0; i < n; ++i) {
        const Mat3& D = A.values[A.diagIdx[i]];
        Mat3 Dinv;
        if (D.invert(Dinv, 1e-14)) {
            invDiag[i] = Dinv;
        } else {
            // Safe scalar Jacobi fallback if block is rank-deficient or zero.
            Mat3 fallback = Mat3::identity();
            for (int d = 0; d < 3; ++d) {
                if (std::abs(D.m[d][d]) > 1e-14) {
                    fallback.m[d][d] = 1.0 / D.m[d][d];
                }
            }
            invDiag[i] = fallback;
        }
    }

    std::vector<Vec3> r = b;
    std::vector<Vec3> z(n);
    for (int i = 0; i < n; ++i) z[i] = invDiag[i] * r[i];

    std::vector<Vec3> p = z;
    std::vector<Vec3> Ap(n);

    double rzOld = vecDot(r, z);
    if (rzOld <= 1e-30 || !std::isfinite(rzOld)) {
        if (outRelResidual) *outRelResidual = std::sqrt(bNormSq);
        return 0;
    }

    const double tolSq = relTol * relTol * bNormSq;
    int iter = 0;
    for (; iter < maxIters; ++iter) {
        A.multiply(p, Ap);
        double pAp = vecDot(p, Ap);
        if (pAp <= 1e-30 || !std::isfinite(pAp)) {
            break;
        }

        double alpha = rzOld / pAp;
        for (int i = 0; i < n; ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
        }

        double rNormSq = vecDot(r, r);
        if (rNormSq <= tolSq) {
            ++iter;
            break;
        }

        for (int i = 0; i < n; ++i) {
            z[i] = invDiag[i] * r[i];
        }
        double rzNew = vecDot(r, z);
        if (rzNew <= 1e-30 || !std::isfinite(rzNew)) {
            ++iter;
            break;
        }

        double beta = rzNew / rzOld;
        for (int i = 0; i < n; ++i) {
            p[i] = z[i] + beta * p[i];
        }
        rzOld = rzNew;
    }

    if (outRelResidual) {
        double rNorm = std::sqrt(std::max(0.0, vecDot(r, r)));
        *outRelResidual = rNorm / std::sqrt(bNormSq);
    }
    return iter;
}

} // namespace cloth
