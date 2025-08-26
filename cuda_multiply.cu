#include "cuda_multiply.cuh"
#include <iostream>
#include <cstdint>
#include <vector>
#include <cstring>

#define TILE_SIZE 16
#define MAX_GRID_Z 65535

#define CUDA_CHECK_ERROR() { \
    cudaError_t err = cudaGetLastError(); \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error: " << cudaGetErrorString(err) << " at line " << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

// Added block_offset parameter for chunked launch
__global__ void batch_block_multiply_kernel(
    const uint64_t* A, const uint64_t* B, uint64_t* C,
    int k, int num_blocks, const int* A_offsets, const int* B_offsets, const int* C_offsets,
    int block_offset
) {
    int block_idx = block_offset + blockIdx.z;
    if (block_idx >= num_blocks) return;

    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    const uint64_t* A_blk = A + A_offsets[block_idx];
    const uint64_t* B_blk = B + B_offsets[block_idx];
    uint64_t* C_blk = C + C_offsets[block_idx];

    __shared__ uint64_t As[TILE_SIZE][TILE_SIZE];
    __shared__ uint64_t Bs[TILE_SIZE][TILE_SIZE];

    uint64_t sum = 0;
    for (int tile = 0; tile < (k + TILE_SIZE - 1) / TILE_SIZE; ++tile) {
        int tiled_i = i;
        int tiled_j = tile * TILE_SIZE + threadIdx.x;
        if (tiled_i < k && tiled_j < k)
            As[threadIdx.y][threadIdx.x] = A_blk[tiled_i * k + tiled_j];
        else
            As[threadIdx.y][threadIdx.x] = 0;

        tiled_i = tile * TILE_SIZE + threadIdx.y;
        tiled_j = j;
        if (tiled_i < k && tiled_j < k)
            Bs[threadIdx.y][threadIdx.x] = B_blk[tiled_i * k + tiled_j];
        else
            Bs[threadIdx.y][threadIdx.x] = 0;

        __syncthreads();

        for (int l = 0; l < TILE_SIZE && (tile * TILE_SIZE + l) < k; ++l) {
            sum += As[threadIdx.y][l] * Bs[l][threadIdx.x];
        }
        __syncthreads();
    }
    if (i < k && j < k)
        C_blk[i * k + j] = sum;
}

void multiply_blocks_cuda_batch(
    const std::vector<const uint64_t*>& A_blocks,
    const std::vector<const uint64_t*>& B_blocks,
    std::vector<uint64_t*>& C_blocks,
    int k
) {
    int num_blocks = A_blocks.size();
    size_t block_bytes = k * k * sizeof(uint64_t);

    // Allocate big contiguous buffers
    uint64_t *d_A, *d_B, *d_C;
    int *d_A_offsets, *d_B_offsets, *d_C_offsets;
    cudaError_t err;

    err = cudaMalloc(&d_A, num_blocks * block_bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_A failed: " << cudaGetErrorString(err) << std::endl;
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc(&d_B, num_blocks * block_bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_B failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A);
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc(&d_C, num_blocks * block_bytes);
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_C failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A);
        cudaFree(d_B);
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc(&d_A_offsets, num_blocks * sizeof(int));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_A_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc(&d_B_offsets, num_blocks * sizeof(int));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_B_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaFree(d_A_offsets);
        exit(EXIT_FAILURE);
    }

    err = cudaMalloc(&d_C_offsets, num_blocks * sizeof(int));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_C_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        cudaFree(d_A_offsets);
        cudaFree(d_B_offsets);
        exit(EXIT_FAILURE);
    }

    // Host-side contiguous buffers and offsets
    std::vector<uint64_t> h_A(num_blocks * k * k), h_B(num_blocks * k * k);
    std::vector<int> h_A_offsets(num_blocks), h_B_offsets(num_blocks), h_C_offsets(num_blocks);

    for (int b = 0; b < num_blocks; ++b) {
        memcpy(&h_A[b * k * k], A_blocks[b], block_bytes);
        memcpy(&h_B[b * k * k], B_blocks[b], block_bytes);
        h_A_offsets[b] = b * k * k;
        h_B_offsets[b] = b * k * k;
        h_C_offsets[b] = b * k * k;
    }

    err = cudaMemcpy(d_A, h_A.data(), num_blocks * block_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to d_A failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    err = cudaMemcpy(d_B, h_B.data(), num_blocks * block_bytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to d_B failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    err = cudaMemcpy(d_A_offsets, h_A_offsets.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to d_A_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    err = cudaMemcpy(d_B_offsets, h_B_offsets.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to d_B_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    err = cudaMemcpy(d_C_offsets, h_C_offsets.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to d_C_offsets failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    // Chunked kernel launch to avoid exceeding grid.z limit
    int blocks_launched = 0;
    while (blocks_launched < num_blocks) {
        int chunk = std::min(MAX_GRID_Z, num_blocks - blocks_launched);

        dim3 block(TILE_SIZE, TILE_SIZE);
        dim3 grid((k + TILE_SIZE - 1) / TILE_SIZE, (k + TILE_SIZE - 1) / TILE_SIZE, chunk);

        batch_block_multiply_kernel<<<grid, block>>>(
            d_A, d_B, d_C, k, num_blocks, d_A_offsets, d_B_offsets, d_C_offsets, blocks_launched
        );
        CUDA_CHECK_ERROR();
        cudaDeviceSynchronize();
        CUDA_CHECK_ERROR();

        blocks_launched += chunk;
    }

    // Copy back results
    std::vector<uint64_t> h_C(num_blocks * k * k);
    err = cudaMemcpy(h_C.data(), d_C, num_blocks * block_bytes, cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        std::cerr << "cudaMemcpy to host failed: " << cudaGetErrorString(err) << std::endl;
        cudaFree(d_A); cudaFree(d_B); cudaFree(d_C); cudaFree(d_A_offsets); cudaFree(d_B_offsets); cudaFree(d_C_offsets);
        exit(EXIT_FAILURE);
    }

    for (int b = 0; b < num_blocks; ++b) {
        memcpy(C_blocks[b], &h_C[b * k * k], block_bytes);
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFree(d_A_offsets);
    cudaFree(d_B_offsets);
    cudaFree(d_C_offsets);
}
