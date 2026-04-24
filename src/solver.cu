#include "solver.cuh"
#include <cuda_runtime.h>
#include <chrono>
#include <iostream>
#include <vector>
#include <queue>

#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if(err != cudaSuccess) { \
        std::cerr << "CUDA Error: " << cudaGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        exit(EXIT_FAILURE); \
    } \
}

// Device kernel for solving independent puzzles
__global__ void solve_kernel(const Board* initial_boards, Board* final_boards, int num_puzzles, int* global_done = nullptr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_puzzles) return;
    
    // Early exit check for single-puzzle parallel mode
    if (global_done != nullptr && *global_done == 1) return;

    uint8_t local_board[81];
    int empty_cells[81];
    int num_empty = 0;
    
    uint16_t row[9] = {0}, col[9] = {0}, box[9] = {0};

    // Load board and initialize constraints
    for (int i = 0; i < 81; ++i) {
        uint8_t val = initial_boards[idx][i];
        local_board[i] = val;
        if (val == 0) {
            empty_cells[num_empty++] = i;
        } else {
            int r = i / 9, c = i % 9, b = (r / 3) * 3 + (c / 3);
            uint16_t m = 1 << (val - 1);
            row[r] |= m; col[c] |= m; box[b] |= m;
        }
    }

    if (num_empty == 0) {
        if (global_done != nullptr) atomicExch(global_done, 1);
        for (int i = 0; i < 81; ++i) final_boards[idx][i] = local_board[i];
        return;
    }

    // Thread-local stack for Iterative DFS
    int depth = 0;
    uint16_t candidates[81]; 
    uint8_t choice[81];      

    // Initial setup for depth 0
    int c_idx = empty_cells[0];
    int start_r = c_idx / 9, start_c = c_idx % 9, start_b = (start_r / 3) * 3 + (start_c / 3);
    candidates[0] = ~(row[start_r] | col[start_c] | box[start_b]) & 0x1FF;
    choice[0] = 0; 
    
    while (depth >= 0 && depth < num_empty) {
        // Quick check for early exit in multi-threaded single mode
        if (global_done != nullptr && *global_done == 1) return;

        // Undo previous choice if exists
        if (choice[depth] > 0) {
            int p_idx = empty_cells[depth];
            int p_r = p_idx / 9, p_c = p_idx % 9, p_b = (p_r / 3) * 3 + (p_c / 3);
            uint16_t m = 1 << (choice[depth] - 1);
            row[p_r] &= ~m; col[p_c] &= ~m; box[p_b] &= ~m;
            local_board[p_idx] = 0;
        }

        // Find next viable candidate
        int val = -1;
        for (int v = choice[depth]; v < 9; ++v) {
            if (candidates[depth] & (1 << v)) {
                val = v + 1;
                break;
            }
        }

        if (val == -1) {
            // Backtrack
            choice[depth] = 0;
            depth--;
        } else {
            // Traverse deeper
            choice[depth] = val;
            int c_idx = empty_cells[depth];
            int r = c_idx / 9, c = c_idx % 9, b = (r / 3) * 3 + (c / 3);
            uint16_t m = 1 << (val - 1);
            row[r] |= m; col[c] |= m; box[b] |= m;
            local_board[c_idx] = val;

            depth++;
            if (depth < num_empty) {
                // Initialize next level
                int n_idx = empty_cells[depth];
                int n_r = n_idx / 9, n_c = n_idx % 9, n_b = (n_r / 3) * 3 + (n_c / 3);
                candidates[depth] = ~(row[n_r] | col[n_c] | box[n_b]) & 0x1FF;
                choice[depth] = 0;
            }
        }
    }

    if (depth == num_empty) {
        // Solved
        if (global_done != nullptr) atomicExch(global_done, 1);
        for (int i = 0; i < 81; ++i) final_boards[idx][i] = local_board[i];
    }
}

// Host Launchers

void solve_batch_gpu(const Board* initial_boards, Board* final_boards, int num_puzzles, double& elapsed_ms) {
    Board *d_initial, *d_final;
    size_t bytes = num_puzzles * sizeof(Board);
    
    CHECK_CUDA(cudaMalloc(&d_initial, bytes));
    CHECK_CUDA(cudaMalloc(&d_final, bytes));
    CHECK_CUDA(cudaMemcpy(d_initial, initial_boards, bytes, cudaMemcpyHostToDevice));
    
    int threadsPerBlock = 256;
    int blocks = (num_puzzles + threadsPerBlock - 1) / threadsPerBlock;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    solve_kernel<<<blocks, threadsPerBlock>>>(d_initial, d_final, num_puzzles, nullptr);
    CHECK_CUDA(cudaDeviceSynchronize());
    
    auto end_time = std::chrono::high_resolution_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    
    CHECK_CUDA(cudaMemcpy(final_boards, d_final, bytes, cudaMemcpyDeviceToHost));
    
    CHECK_CUDA(cudaFree(d_initial));
    CHECK_CUDA(cudaFree(d_final));
}

// Simple CPU BFS expander for solving a single puzzle concurrently
void expand_puzzle(const Board& initial, std::vector<Board>& partials, int max_depth) {
    std::queue<std::pair<Board, int>> q;
    q.push({initial, 0});
    
    while (!q.empty() && partials.size() < 10000) {
        auto [b, depth] = q.front();
        q.pop();

        int first_empty = -1;
        for (int i = 0; i < 81; ++i) {
            if (b[i] == 0) { first_empty = i; break; }
        }

        if (first_empty == -1 || depth >= max_depth) {
            partials.push_back(b);
            continue;
        }

        // Determine valid constraints for the first empty cell
        uint16_t row = 0, col = 0, box = 0;
        for(int i=0; i<81; ++i) {
            if(b[i] > 0) {
                int r = i/9, c = i%9, bx = (r/3)*3 + (c/3);
                uint16_t m = 1 << (b[i]-1);
                if (first_empty/9 == r) row |= m;
                if (first_empty%9 == c) col |= m;
                if (((first_empty/9)/3)*3 + (first_empty%9)/3 == bx) box |= m;
            }
        }

        uint16_t mask = ~(row | col | box) & 0x1FF;
        for (int val = 0; val < 9; ++val) {
            if (mask & (1 << val)) {
                Board next_b;
                std::memcpy(next_b, b, sizeof(Board));
                next_b[first_empty] = val + 1;
                q.push({next_b, depth + 1});
            }
        }
    }
    
    while(!q.empty()) {
        partials.push_back(q.front().first);
        q.pop();
    }
}

void solve_single_gpu(const Board& initial_board, Board& final_board, double& elapsed_ms) {
    auto start_time = std::chrono::high_resolution_clock::now();

    // 1. CPU Expand (BFS)
    std::vector<Board> partials;
    int expand_depth = 4; // Arbitrary depth to get enough branching
    expand_puzzle(initial_board, partials, expand_depth);

    int num_puzzles = partials.size();
    if(num_puzzles == 0) {
        elapsed_ms = 0;
        return;
    }

    // 2. GPU Solve Process
    Board *d_initial, *d_final;
    int *d_done;
    size_t bytes = num_puzzles * sizeof(Board);
    
    CHECK_CUDA(cudaMalloc(&d_initial, bytes));
    CHECK_CUDA(cudaMalloc(&d_final, bytes));
    CHECK_CUDA(cudaMalloc(&d_done, sizeof(int)));
    
    CHECK_CUDA(cudaMemset(d_done, 0, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_initial, partials.data(), bytes, cudaMemcpyHostToDevice));
    
    int threadsPerBlock = 256;
    int blocks = (num_puzzles + threadsPerBlock - 1) / threadsPerBlock;
    
    solve_kernel<<<blocks, threadsPerBlock>>>(d_initial, d_final, num_puzzles, d_done);
    CHECK_CUDA(cudaDeviceSynchronize());
    
    auto end_time = std::chrono::high_resolution_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    
    // Evaluate which one solved it
    std::vector<Board> host_finals(num_puzzles);
    CHECK_CUDA(cudaMemcpy(host_finals.data(), d_final, bytes, cudaMemcpyDeviceToHost));
    
    for (int i = 0; i < num_puzzles; ++i) {
        // Quick check if thread completed a valid board
        // An unsolved board will retain zero elements or invalid constraints.
        // A successfully completed board generated by solve_kernel will have all non-zero.
        bool solved = true;
        for (int c = 0; c < 81; ++c) {
            if (host_finals[i][c] == 0) {
                solved = false; break;
            }
        }
        if (solved) {
            std::memcpy(final_board, host_finals[i], sizeof(Board));
            break;
        }
    }
    
    CHECK_CUDA(cudaFree(d_initial));
    CHECK_CUDA(cudaFree(d_final));
    CHECK_CUDA(cudaFree(d_done));
}
