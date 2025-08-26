#include "sparse_matrix.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <algorithm>

SparseMatrix read_sparse_matrix(const std::string& path, int k) {
    SparseMatrix mat;
    mat.k = k;

    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "Failed to open file: " << path << std::endl;
        exit(1);
    }

    // Read dimensions
    fin >> mat.height >> mat.width;

    // Read number of nonzero blocks
    int num_blocks;
    fin >> num_blocks;

    for (int i = 0; i < num_blocks; ++i) {
        Block block;
        // Read block starting row and column
        fin >> block.row >> block.col;

        // Determine actual block size (for edge blocks)
        int block_rows = k;
        int block_cols = k;
        block.values.resize(k * k, 0);

        // Read block values (row-major order)
        for (int row = 0; row < block_rows; ++row) {
            for (int col = 0; col < block_cols; ++col) {
                uint64_t val;
                fin >> val;
                block.values[row * k + col] = val;
            }
        }
        mat.blocks.push_back(block);
    }
    return mat;
}


void write_sparse_matrix(const std::string& path, const SparseMatrix& mat) {
    std::ofstream fout(path);
    if (!fout) {
        std::cerr << "Failed to open file for writing: " << path << std::endl;
        exit(1);
    }

    // Collect only non-zero blocks
    std::vector<const Block*> nonzero_blocks;
    for (const auto& block : mat.blocks) {
        bool is_nonzero = false;
        for (auto v : block.values) {
            if (v != 0) {
                is_nonzero = true;
                break;
            }
        }
        if (is_nonzero) {
            nonzero_blocks.push_back(&block);
        }
    }

    // Write dimensions
    fout << mat.height << " " << mat.width << "\n";

    // Write number of nonzero blocks
    fout << nonzero_blocks.size() << "\n";

    // For each nonzero block: write position, then values (row-major)
    for (const auto* block : nonzero_blocks) {
        fout << block->row << " " << block->col << "\n";
        int block_rows = mat.k;
        int block_cols = mat.k;
        for (int row = 0; row < block_rows; ++row) {
            for (int col = 0; col < block_cols; ++col) {
                fout << block->values[row * mat.k + col];
                if (col != block_cols - 1)
                    fout << " ";
            }
            fout << "\n";
        }
    }
}

