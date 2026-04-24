#include "solver.cuh"
#include <iostream>
#include <cstring>

void print_board(const Board& b) {
    for (int r = 0; r < 9; ++r) {
        if (r > 0 && r % 3 == 0) std::cout << "------+-------+------\n";
        for (int c = 0; c < 9; ++c) {
            if (c > 0 && c % 3 == 0) std::cout << "| ";
            if (b[r * 9 + c] == 0) std::cout << ". ";
            else std::cout << (int)b[r * 9 + c] << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

bool parse_board(const char* str, Board& b) {
    int count = 0;
    while (*str && count < 81) {
        if (*str >= '1' && *str <= '9') {
            b[count++] = *str - '0';
        } else if (*str == '.' || *str == '0') {
            b[count++] = 0;
        }
        str++;
    }
    return count == 81;
}

void compute_constraints(const Board& b, Constraints& c) {
    memset(&c, 0, sizeof(Constraints));
    for (int i = 0; i < 81; ++i) {
        if (b[i] > 0) {
            int val = b[i] - 1;
            int r = i / 9;
            int col = i % 9;
            int box_idx = (r / 3) * 3 + (col / 3);
            
            uint16_t mask = 1 << val;
            c.row[r] |= mask;
            c.col[col] |= mask;
            c.box[box_idx] |= mask;
        }
    }
}

bool is_solved(const Board& b) {
    Constraints c;
    compute_constraints(b, c);
    for (int i = 0; i < 9; ++i) {
        if (c.row[i] != 0x1FF || c.col[i] != 0x1FF || c.box[i] != 0x1FF) {
            return false;
        }
    }
    return true;
}

bool validate_solution(const Board& original, const Board& solved) {
    for (int i = 0; i < 81; ++i) {
        if (original[i] != 0 && original[i] != solved[i]) return false;
    }
    return is_solved(solved);
}
