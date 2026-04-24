#include "solver.cuh"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>

void run_single_mode(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Failed to open puzzle file: " << filename << "\n";
        return;
    }

    std::string line;
    if (!std::getline(file, line)) {
        std::cerr << "File is empty.\n";
        return;
    }

    Board initial_board;
    if (!parse_board(line.c_str(), initial_board)) {
        std::cerr << "Failed to parse board from file.\n";
        return;
    }

    std::cout << "Initial Puzzle:\n";
    print_board(initial_board);

    Board final_board_cpu, final_board_gpu;
    double time_cpu = 0, time_gpu = 0;

    std::cout << "Solving on CPU...\n";
    solve_single_cpu(initial_board, final_board_cpu, time_cpu);
    std::cout << "CPU Time: " << time_cpu << " ms\n";

    std::cout << "Solving on GPU...\n";
    solve_single_gpu(initial_board, final_board_gpu, time_gpu);
    std::cout << "GPU Time: " << time_gpu << " ms\n";

    std::cout << "GPU Solution:\n";
    print_board(final_board_gpu);
    
    if (validate_solution(initial_board, final_board_gpu)) {
        std::cout << "GPU Solution is VALID!\n";
    } else {
        std::cout << "GPU Solution is INVALID!\n";
    }
}

void run_batch_mode(const std::string& filename) {
    std::ifstream file(filename);
    if (!file) {
        std::cerr << "Failed to open puzzle file: " << filename << "\n";
        return;
    }

    std::vector<Board> initial_boards;
    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        Board b;
        if (parse_board(line.c_str(), b)) {
            initial_boards.push_back(b);
        }
    }

    int N = initial_boards.size();
    if (N == 0) {
        std::cerr << "No valid puzzles parsed.\n";
        return;
    }

    std::cout << "Loaded " << N << " puzzles.\n";

    std::vector<Board> final_boards_cpu(N);
    std::vector<Board> final_boards_gpu(N);
    double time_cpu = 0, time_gpu = 0;

    std::cout << "Solving on CPU...\n";
    solve_batch_cpu(initial_boards.data(), final_boards_cpu.data(), N, time_cpu);
    
    std::cout << "Solving on GPU...\n";
    solve_batch_gpu(initial_boards.data(), final_boards_gpu.data(), N, time_gpu);

    std::cout << "\n=== Benchmark Results ===\n";
    std::cout << "Total Puzzles: " << N << "\n";
    std::cout << "CPU Time: " << time_cpu << " ms (" << (N / (time_cpu / 1000.0)) << " puzzles/sec)\n";
    std::cout << "GPU Time: " << time_gpu << " ms (" << (N / (time_gpu / 1000.0)) << " puzzles/sec)\n";
    std::cout << "Speedup: " << (time_cpu / time_gpu) << "x\n";

    // Validate a random subset or all
    int invalid_count = 0;
    for(int i = 0; i < N; ++i) {
        if (!validate_solution(initial_boards[i], final_boards_gpu[i])) {
            invalid_count++;
        }
    }
    
    if (invalid_count == 0) {
        std::cout << "All GPU solutions verified correctly!\n";
    } else {
        std::cout << invalid_count << " GPU solutions failed validation!\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage:\n"
                  << "  " << argv[0] << " single <puzzle_file>\n"
                  << "  " << argv[0] << " batch <puzzles_file>\n";
        return EXIT_FAILURE;
    }

    std::string mode = argv[1];
    std::string filename = argv[2];

    if (mode == "single") {
        run_single_mode(filename);
    } else if (mode == "batch") {
        run_batch_mode(filename);
    } else {
        std::cerr << "Unknown mode: " << mode << "\n";
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
