#pragma once
#include <cstdint>
#include <cstddef>
#include <vector>

// Host function to batch-multiply many k x k blocks using CUDA (fast, recommended)
void multiply_blocks_cuda_batch(
    const std::vector<const uint64_t*>& A_blocks,
    const std::vector<const uint64_t*>& B_blocks,
    std::vector<uint64_t*>& C_blocks,
    int k
);
