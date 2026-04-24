#ifndef SOLVER_CUH
#define SOLVER_CUH

#include <cstdint>

// Represent board as 81-byte flat array (0 = empty)
typedef uint8_t Board[81];

// Bitmask constraints (per row, col, 3x3 box)
struct Constraints {
    uint16_t row[9];   // 9-bit mask of used digits
    uint16_t col[9];
    uint16_t box[9];
};

// Node structure for iterative Thread Local Stack backtracking
struct StateNode {
    int cell_index;
    uint16_t candidates;
};

// Function prototypes
void solve_single_cpu(const Board& initial_board, Board& final_board, double& elapsed_ms);
void solve_batch_cpu(const Board* initial_boards, Board* final_boards, int num_puzzles, double& elapsed_ms);

void solve_single_gpu(const Board& initial_board, Board& final_board, double& elapsed_ms);
void solve_batch_gpu(const Board* initial_boards, Board* final_boards, int num_puzzles, double& elapsed_ms);

// Utilities defined in utils.cu
void print_board(const Board& b);
bool parse_board(const char* str, Board& b);
void compute_constraints(const Board& b, Constraints& c);
bool is_solved(const Board& b);
bool validate_solution(const Board& original, const Board& solved);

#endif // SOLVER_CUH
