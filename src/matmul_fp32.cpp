#include "matmul.h"

#include <cmath>
#include <stdexcept>

std::vector<float> matmul_with_transposed_rhs_fp32(const std::vector<float> &A,
                                                   const std::vector<float> &B,
                                                   std::size_t rowsA,
                                                   std::size_t colsA,
                                                   std::size_t rowsB,
                                                   std::size_t colsB) {
    if (colsA != colsB) {
        throw std::invalid_argument(
            "Inner dimensions must match to multiply A and B^T.");
    }

    std::vector<float> result(rowsA * rowsB, 0.0f);
    for (std::size_t i = 0; i < rowsA; ++i) {
        for (std::size_t j = 0; j < rowsB; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < colsA; ++k) {
                sum += A[i * colsA + k] * B[j * colsB + k];
            }
            result[i * rowsB + j] = sum;
        }
    }
    return result;
}

std::vector<float> elementwise_abs_diff(const std::vector<float> &lhs,
                                        const std::vector<float> &rhs) {
    if (lhs.size() != rhs.size()) {
        throw std::invalid_argument(
            "Mismatch in vector sizes when computing diff.");
    }

    std::vector<float> diff(lhs.size());
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        diff[i] = std::fabs(lhs[i] - rhs[i]);
    }
    return diff;
}
