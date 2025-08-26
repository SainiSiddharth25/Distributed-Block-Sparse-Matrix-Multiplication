// main.cpp
#include <mpi.h>
#include <omp.h>
#include <vector>
#include <string>
#include <iostream>
#include <fstream>
#include <algorithm>

#include "sparse_matrix.h"
#include "sparse_multiply.h"
#include "cuda_multiply.cuh"
#include "utils.h"

using namespace std;

// Helper: Read size file
void read_size_file(const std::string& path, int& N, int& k) {
    std::ifstream fin(path);
    if (!fin) {
        std::cerr << "Failed to open size file: " << path << std::endl;
        exit(1);
    }
    fin >> N >> k;
    if (!fin) {
        std::cerr << "Error reading N and k from size file: " << path << std::endl;
        exit(1);
    }
}

// Helper: Send a SparseMatrix
void send_sparse_matrix(const SparseMatrix& mat, int destination) {
    MPI_Send(&mat.height, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);
    MPI_Send(&mat.width, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);
    MPI_Send(&mat.k, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);

    int num_blocks = mat.blocks.size();
    MPI_Send(&num_blocks, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);

    for (const Block& block : mat.blocks) {
        MPI_Send(&block.row, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);
        MPI_Send(&block.col, 1, MPI_INT, destination, 0, MPI_COMM_WORLD);
        MPI_Send(block.values.data(), block.values.size(), MPI_UINT64_T, destination, 0, MPI_COMM_WORLD);
    }
}

// Helper: Receive a SparseMatrix
SparseMatrix recv_sparse_matrix(int source) {
    MPI_Status status;
    SparseMatrix mat;

    MPI_Recv(&mat.height, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);
    MPI_Recv(&mat.width, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);
    MPI_Recv(&mat.k, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);

    int num_blocks;
    MPI_Recv(&num_blocks, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);

    mat.blocks.resize(num_blocks);

    for (int i = 0; i < num_blocks; ++i) {
        MPI_Recv(&mat.blocks[i].row, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);
        MPI_Recv(&mat.blocks[i].col, 1, MPI_INT, source, 0, MPI_COMM_WORLD, &status);
        mat.blocks[i].values.resize(mat.k * mat.k);
        MPI_Recv(mat.blocks[i].values.data(), mat.k * mat.k, MPI_UINT64_T, source, 0, MPI_COMM_WORLD, &status);
    }

    return mat;
}

// Helper: Broadcast all matrices
void broadcast_matrices(std::vector<SparseMatrix>& matrices, int root) {
    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int num_matrices = matrices.size();
    MPI_Bcast(&num_matrices, 1, MPI_INT, root, MPI_COMM_WORLD);

    if (rank != root) {
        matrices.resize(num_matrices);
    }

    for (int idx = 0; idx < num_matrices; ++idx) {
        SparseMatrix& mat = matrices[idx];

        MPI_Bcast(&mat.height, 1, MPI_INT, root, MPI_COMM_WORLD);
        MPI_Bcast(&mat.width, 1, MPI_INT, root, MPI_COMM_WORLD);
        MPI_Bcast(&mat.k, 1, MPI_INT, root, MPI_COMM_WORLD);

        int num_blocks = mat.blocks.size();
        MPI_Bcast(&num_blocks, 1, MPI_INT, root, MPI_COMM_WORLD);

        if (rank != root) {
            mat.blocks.resize(num_blocks);
        }

        for (int i = 0; i < num_blocks; ++i) {
            MPI_Bcast(&mat.blocks[i].row, 1, MPI_INT, root, MPI_COMM_WORLD);
            MPI_Bcast(&mat.blocks[i].col, 1, MPI_INT, root, MPI_COMM_WORLD);

            if (rank != root) {
                mat.blocks[i].values.resize(mat.k * mat.k);
            }

            MPI_Bcast(mat.blocks[i].values.data(), mat.k * mat.k, MPI_UINT64_T, root, MPI_COMM_WORLD);
        }
    }
}

// Local reduction: just multiply from left to right
void local_reduce(std::vector<SparseMatrix>& local_matrices) {
    if (local_matrices.empty()) return;

    SparseMatrix result = local_matrices[0];
    for (size_t i = 1; i < local_matrices.size(); ++i) {
        result = multiply_sparse_gpu(result, local_matrices[i]);
    }
    local_matrices.clear();
    local_matrices.push_back(std::move(result));
}

int main(int argc, char** argv) {
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, nullptr);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2) {
        if (rank == 0) std::cerr << "Usage: a4 <folder>" << std::endl;
        MPI_Finalize();
        return 1;
    }
    std::string folder = argv[1];

    // 1. Read size file
    int N, k;
    if (rank == 0) read_size_file(folder + "/size", N, k);
    //cout<<N<<endl;
    MPI_Bcast(&N, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // 2. Read all matrices
    std::vector<SparseMatrix> matrices;
    for (int i = 0; i < N; ++i) {
        matrices.push_back(read_sparse_matrix(folder + "/matrix" + std::to_string(i + 1), k));
    }
    //cout<<matrices.size()<<endl;
    while (matrices.size() > 1) {
        // 3. Distribute matrices contiguously
        std::vector<SparseMatrix> local_matrices;
        size_t total = matrices.size();


        size_t normal_chunk_size = (total + size - 1) / size;
        size_t start = 0, end = 0;
        if (normal_chunk_size > 1) {
            start = rank * normal_chunk_size;
            end = std::min(start + normal_chunk_size, total);
        } else {
            size_t max_full_processes = total / 2;
            if (rank < max_full_processes) {
                start = rank * 2;
                end = start + 2;
            } else if (rank == max_full_processes && total % 2 != 0) {
                start = rank * 2;
                end = start + 1;
            } else {
                start = end = 0;
            }
            end = std::min(end, total);
        }

        //cout<<rank<<" "<<local_matrices.size()<<endl;
        // 4. Local reduction: multiply matrices from left to right
        //cout<<"here1"<<endl;
        for (size_t i = start; i < end; ++i) {
            local_matrices.push_back(std::move(matrices[i]));
        }
        local_reduce(local_matrices);

        //cout<<"here2"<<endl;

        // 5. Gather the results
        int local_count = local_matrices.size(); // will be 0 or 1
        std::vector<int> all_counts(size);
        MPI_Gather(&local_count, 1, MPI_INT, all_counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
        
        //cout<<local_count<<endl;

        if (rank == 0) {
            matrices.clear();
            for (int proc = 0; proc < size; ++proc) {
                for (int j = 0; j < all_counts[proc]; ++j) {
                    if (proc == 0) {
                        // Use local_matrices directly
                        matrices.push_back(std::move(local_matrices[j]));
                    } else {
                        // Receive from other processes
                        SparseMatrix mat = recv_sparse_matrix(proc);
                        matrices.push_back(std::move(mat));
                    }
                }
            }
        } else {
            for (size_t i = 0; i < local_matrices.size(); ++i) {
                send_sparse_matrix(local_matrices[i], 0);
            }
        }
        
        
        // 6. Broadcast updated matrices to all processes
        //cout<<"here"<<endl;
        broadcast_matrices(matrices, 0);
        // cout<<matrices.size()<<" "<<rank<<endl;
        // for(int i=0;i<matrices.size();i++){
        //     cout<<matrices[i].height<<" "<<matrices[i].width<<endl;
        // }
        // if (rank == 0 && matrices.size()==2) {
        //     std::ofstream fout("matrices_after_broadcast.txt");
        //     if (!fout) {
        //         std::cerr << "Failed to open output file." << std::endl;
        //         return 0;
        //     }
        //     fout << matrices.size() << std::endl;
        //     for (const auto& mat : matrices) {
        //         fout << mat.height << " " << mat.width << " " << mat.k << " " << mat.blocks.size() << std::endl;
        //         for (const auto& block : mat.blocks) {
        //             fout << block.row << " " << block.col << std::endl;
        //         }
        //         for (const auto& block : mat.blocks) {
        //             for (auto val : block.values) {
        //                 fout << val << " ";
        //             }
        //             fout << std::endl;
        //         }
        //     }
        //     fout.close();
        // }
        
    }

    // 7. Rank 0 writes final result
    if (rank == 0) {
        std::sort(matrices[0].blocks.begin(), matrices[0].blocks.end(), [](const Block& a, const Block& b) {
            return (a.row < b.row) || (a.row == b.row && a.col < b.col);
        });
    
        write_sparse_matrix("matrix", matrices[0]);
    }
    

    MPI_Finalize();
    return 0;
}
