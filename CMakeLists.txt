cmake_minimum_required(VERSION 3.18)
project(SudokuCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Request at least sm_75 architecture for Turing/RTX support
set(CMAKE_CUDA_ARCHITECTURES 75-real)

# Common include directories
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/src)

# Define the source files
set(SOURCES
    src/main.cpp
    src/cpu_solver.cpp
    src/solver.cu
    src/utils.cu
)

# Main executable
add_executable(sudoku_cuda ${SOURCES})

# Test executable
add_executable(test_solutions tests/test_solutions.cpp src/cpu_solver.cpp src/solver.cu src/utils.cu)
target_include_directories(test_solutions PRIVATE src)
