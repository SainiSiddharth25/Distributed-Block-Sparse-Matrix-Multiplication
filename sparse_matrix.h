// sparse_matrix.h
#pragma once
#include <vector>
#include <string>

struct Block {
    int row, col;
    std::vector<uint64_t> values; // size k*k
};
struct SparseMatrix {
    int height, width, k;
    std::vector<Block> blocks;
};

SparseMatrix read_sparse_matrix(const std::string& path, int k);
void write_sparse_matrix(const std::string& path, const SparseMatrix& mat);
