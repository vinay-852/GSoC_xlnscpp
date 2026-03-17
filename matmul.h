#ifndef MATMUL_H
#define MATMUL_H

#include <vector>

std::vector<float> matmul_with_transposed_rhs_fp32(const std::vector<float> &A,
                                                   const std::vector<float> &B,
                                                   std::size_t rowsA,
                                                   std::size_t colsA,
                                                   std::size_t rowsB,
                                                   std::size_t colsB);

std::vector<float> matmul_with_transposed_rhs_xlns32(const std::vector<float> &A,
                                                     const std::vector<float> &B,
                                                     std::size_t rowsA,
                                                     std::size_t colsA,
                                                     std::size_t rowsB,
                                                     std::size_t colsB);

std::vector<float> matmul_with_transposed_rhs_xlns16(const std::vector<float> &A,
                                                     const std::vector<float> &B,
                                                     std::size_t rowsA,
                                                     std::size_t colsA,
                                                     std::size_t rowsB,
                                                     std::size_t colsB);

std::vector<float> elementwise_abs_diff(const std::vector<float> &lhs,
                                        const std::vector<float> &rhs);

#endif  // MATMUL_H
