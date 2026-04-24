#include "solver.cuh"
#include <chrono>
#include <vector>
#include <cstring>

// CPU recursive backtracking solver
bool solve_recursive(Board& b, Constraints& c) {
    int best_cell = -1;
    int min_candidates = 10;
    uint16_t best_mask = 0;

    // Find the empty cell with the fewest candidates (MRV heuristic)
    for (int i = 0; i < 81; ++i) {
        if (b[i] == 0) {
            int r = i / 9;
            int col = i % 9;
            int box = (r / 3) * 3 + (col / 3);
            
            // Mask of used digits for this cell
            uint16_t used = c.row[r] | c.col[col] | c.box[box];
            // Mask of available digits (1 indicates available)
            uint16_t available = (~used) & 0x1FF;
            
            int num_candidates = __builtin_popcount(available);
            
            if (num_candidates == 0) return false; // Dead end
            
            if (num_candidates < min_candidates) {
                min_candidates = num_candidates;
                best_cell = i;
                best_mask = available;
            }
        }
    }

    if (best_cell == -1) return true; // Solved

    int r = best_cell / 9;
    int col = best_cell % 9;
    int box = (r / 3) * 3 + (col / 3);

    // Try all candidates
    for (int val = 0; val < 9; ++val) {
        uint16_t bit = 1 << val;
        if (best_mask & bit) {
            // Apply digit
            b[best_cell] = val + 1;
            c.row[r] |= bit;
            c.col[col] |= bit;
            c.box[box] |= bit;

            if (solve_recursive(b, c)) return true;

            // Backtrack
            b[best_cell] = 0;
            c.row[r] &= ~bit;
            c.col[col] &= ~bit;
            c.box[box] &= ~bit;
        }
    }

    return false;
}

void solve_single_cpu(const Board& initial_board, Board& final_board, double& elapsed_ms) {
    std::memcpy(final_board, initial_board, sizeof(Board));
    Constraints c;
    
    auto start_time = std::chrono::high_resolution_clock::now();
    
    // Using utils function directly, wait, compute_constraints uses utils.cu 
    // We didn't expose constraint computation in cpu_solver explicitly except via utils
    // Wait, utils is compiled with NVCC or g++? 
    // compute_constraints is defined in solver.cuh.
    compute_constraints(final_board, c);
    
    solve_recursive(final_board, c);
    
    auto end_time = std::chrono::high_resolution_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
}

void solve_batch_cpu(const Board* initial_boards, Board* final_boards, int num_puzzles, double& elapsed_ms) {
    auto start_time = std::chrono::high_resolution_clock::now();
    
    for (int i = 0; i < num_puzzles; ++i) {
        std::memcpy(final_boards[i], initial_boards[i], sizeof(Board));
        Constraints c;
        compute_constraints(final_boards[i], c);
        solve_recursive(final_boards[i], c);
    }
    
    auto end_time = std::chrono::high_resolution_clock::now();
    elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
}
