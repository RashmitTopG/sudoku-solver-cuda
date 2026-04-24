#include "solver.cuh"
#include <iostream>
#include <cassert>
#include <cstring>

void test_single_cpu() {
    const char* puzzle = "530070000600195000098000060800060003400803001700020006060000280000419005000080079";
    Board board, solved;
    bool parsed = parse_board(puzzle, board);
    assert(parsed && "Failed to parse puzzle");
    
    double elapsed_ms = 0;
    solve_single_cpu(board, solved, elapsed_ms);
    
    assert(is_solved(solved) && "Puzzle not fully solved by CPU");
    assert(validate_solution(board, solved) && "Invalid solution by CPU");
    std::cout << "[PASS] CPU Single Solver (" << elapsed_ms << " ms)" << std::endl;
}

void test_single_gpu() {
    const char* puzzle = "530070000600195000098000060800060003400803001700020006060000280000419005000080079";
    Board board, solved;
    bool parsed = parse_board(puzzle, board);
    assert(parsed && "Failed to parse puzzle");

    double elapsed_ms = 0;
    solve_single_gpu(board, solved, elapsed_ms);
    
    // Validate GPU output
    assert(is_solved(solved) && "Puzzle not fully solved by GPU");
    assert(validate_solution(board, solved) && "Invalid solution by GPU");
    std::cout << "[PASS] GPU Single Solver (" << elapsed_ms << " ms)" << std::endl;
}

int main() {
    std::cout << "Running unit tests for Sudoku solvers..." << std::endl;
    
    test_single_cpu();
    test_single_gpu();
    
    std::cout << "All automated tests passed successfully." << std::endl;
    return 0;
}
