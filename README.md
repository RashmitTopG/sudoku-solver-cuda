# CUDA-Accelerated Sudoku Solver

A high-performance parallel Sudoku solver utilizing NVIDIA CUDA technology. This project demonstrates constraint programming and search space parallelization on a GPU to solve massive batches of Sudoku puzzles, or quickly tackle complex puzzles via BFS-DFS mapping.

## Motivation
Backtracking algorithms for constraint satisfaction problems are naturally recursive and branch-heavy. By leveraging bitmask constraint tracking and GPU thread parallelism, we can dramatically speed up the tree search process.

## Build Instructions

### Prerequisites
- C++17 compliant compiler (e.g., GCC 7+ on Linux, Clang 5+, MSVC 19.14+)
- NVIDIA CUDA Toolkit 11.x or newer
- CMake 3.18+

### Steps
```bash
mkdir build
cd build
cmake ..
make -j
```

## Usage

### Single Mode
Solves a single, complex Sudoku puzzle by exploring parallel branches on the GPU.
```bash
./sudoku_cuda single ../puzzles/hard.txt
```

### Batch Mode
Solves thousands of puzzles in parallel, mapping one puzzle per CUDA thread.
```bash
./sudoku_cuda batch ../puzzles/batch_1000.txt
```

## Performance Setup Placeholder
*Note: Run benchmark metrics are measured using batch mode over thousands of standard puzzles.*

| Solver | Puzzles/Sec | Hardware |
|--------|-------------|----------|
| CPU    | TBD         | TBD      |
| GPU    | TBD         | TBD      |

## Algorithm Architecture

### Single Puzzle (BFS/DFS hybrid)
1. **CPU Side (BFS)**: Parse the board and iteratively find empty cells to guess digits until roughly 10,000 to 50,000 partial valid boards are generated.
2. **GPU Side (DFS)**: Each thread takes one partial board and runs a localized, stack-based Depth-First Search with backtracking to find the solution. Early-exit is triggered via CUDA atomics when the first thread finds the final solution.

### Batch Processing
1. Parses $N$ total puzzles into pinned memory.
2. Launches kernels with flat execution mapping ($1$ thread per puzzle).
3. Each thread uses an iterative, bounded-stack DFS to solve its assigned puzzle and stores the result back.

### Constraints Structure
To avoid expensive division and modulo math during search, bitmasks are used to quickly query valid digits for a row, column, and 3x3 box:
```c
struct Constraints {
    uint16_t row[9];
    uint16_t col[9];
    uint16_t box[9];
};
```

## Known Limitations and Future Work
- Thread-local stack implementation limits puzzle dimensions mostly to $9\times 9$. Expanding to $16\times 16$ would drastically increase local register memory pressure.
- Constant branch divergence in the DFS single-mode impacts warp efficiency. Sorting partial boards by difficulty or structural similarity could improve SIMT execution.
