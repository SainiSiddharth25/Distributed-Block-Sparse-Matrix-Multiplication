#include <unordered_map>
#include <vector>
#include <tuple>
#include <iostream>
#include "sparse_matrix.h"
#include "cuda_multiply.cuh"

using namespace std;
// Helper for keying by (row, col)
struct BlockPos {
    int row, col;
    bool operator==(const BlockPos& other) const {
        return row == other.row && col == other.col;
    }
};
namespace std {
    template<> struct hash<BlockPos> {
        std::size_t operator()(const BlockPos& p) const {
            return std::hash<int>()(p.row) ^ (std::hash<int>()(p.col) << 1);
        }
    };
}

SparseMatrix multiply_sparse_gpu(const SparseMatrix& A, const SparseMatrix& B) {
    SparseMatrix C;
    C.height = A.height;
    C.width = B.width;
    C.k = A.k;

    // 1. Find all block pairs to multiply
    struct BlockPair { size_t a, b; BlockPos pos; };
    std::vector<BlockPair> pairs;
    for (size_t i = 0; i < A.blocks.size(); ++i) {
        for (size_t j = 0; j < B.blocks.size(); ++j) {
            if (A.blocks[i].col == B.blocks[j].row) { // Corrected: match global indices
                pairs.push_back({i, j, {A.blocks[i].row, B.blocks[j].col}});
            }
        }
    }
    int num_pairs = pairs.size();
    if (num_pairs == 0) return C;

    // 2. Prepare batch arrays
    std::vector<const uint64_t*> A_ptrs(num_pairs), B_ptrs(num_pairs);
    std::vector<std::vector<uint64_t>> products(num_pairs, std::vector<uint64_t>(C.k * C.k));
    std::vector<uint64_t*> C_ptrs(num_pairs);
    for (int p = 0; p < num_pairs; ++p) {
        A_ptrs[p] = A.blocks[pairs[p].a].values.data();
        B_ptrs[p] = B.blocks[pairs[p].b].values.data();
        C_ptrs[p] = products[p].data();
    }

    // 3. Batch multiply on GPU (no modulus)
    multiply_blocks_cuda_batch(A_ptrs, B_ptrs, C_ptrs, C.k);
    //std::cout << "Number of output blocks: " << C_ptrs.size() << std::endl;

    // 4. Accumulate results
    std::unordered_map<BlockPos, std::vector<uint64_t>> block_map;
    for (int p = 0; p < num_pairs; ++p) {
        auto& acc = block_map[pairs[p].pos];
        if (acc.empty()) acc.resize(C.k * C.k, 0);
        for (int idx = 0; idx < C.k * C.k; ++idx) {
            acc[idx] += products[p][idx];
            //cout<<acc[idx]<<endl;
        }
        
    }

    // 5. Convert to C.blocks
    for (const auto& entry : block_map) {
        Block block;
        block.row = entry.first.row;
        block.col = entry.first.col;
        block.values = entry.second;
        C.blocks.push_back(std::move(block));
    }
    return C;
}
