#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "matmul.h"

namespace {

void print_matrix(const std::vector<float> &matrix, std::size_t rows,
                  std::size_t cols, const std::string &label) {
    std::cout << label << '\n';
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) {
            std::cout << std::setw(12) << matrix[i * cols + j];
        }
        std::cout << '\n';
    }
}

}

int main() {
    const std::size_t rowsA = 4;
    const std::size_t colsA = 2;
    const std::size_t rowsB = 3;
    const std::size_t colsB = 2;

    const std::vector<float> matrixA = {
        2.0f, 8.0f,
        5.0f, 1.0f,
        4.0f, 2.0f,
        8.0f, 6.0f,
    };

    const std::vector<float> matrixB = {
        10.0f, 5.0f,
        9.0f, 9.0f,
        5.0f, 4.0f,
    };

    const auto result_fp = matmul_with_transposed_rhs_fp32(
        matrixA, matrixB, rowsA, colsA, rowsB, colsB);
    const auto result_xlns32 = matmul_with_transposed_rhs_xlns32(
        matrixA, matrixB, rowsA, colsA, rowsB, colsB);
    const auto result_xlns16 = matmul_with_transposed_rhs_xlns16(
        matrixA, matrixB, rowsA, colsA, rowsB, colsB);

    std::cout << std::fixed << std::setprecision(6);
    print_matrix(result_fp, rowsA, rowsB, "FP32 result (A * B^T):");
    std::cout << '\n';
    print_matrix(result_xlns32, rowsA, rowsB, "XLNS32 result (A * B^T):");
    std::cout << '\n';
    print_matrix(result_xlns16, rowsA, rowsB, "XLNS16 result (A * B^T):");
    std::cout << "\n";

    print_matrix(elementwise_abs_diff(result_fp, result_xlns32), rowsA, rowsB,
                 "|FP32 - XLNS32|:");
    std::cout << '\n';
    print_matrix(elementwise_abs_diff(result_fp, result_xlns16), rowsA, rowsB,
                 "|FP32 - XLNS16|:");
    std::cout << '\n';
    print_matrix(
        elementwise_abs_diff(result_xlns32, result_xlns16), rowsA, rowsB,
        "|XLNS32 - XLNS16|:");

    return 0;
}
