// utils.h
// utils.h
#pragma once
#include <string>

void read_size_file(const std::string& path, int& N, int& k);

#include <vector>
#include "sparse_matrix.h"
std::vector<int> compute_greedy_order(const std::vector<SparseMatrix>& matrices) {
    // Implement a heuristic: e.g., always multiply the pair with the fewest nonzero blocks first
    // Return the order as a vector of indices
    std::vector<int> order;
    // ... implement heuristic
    return order;
}
