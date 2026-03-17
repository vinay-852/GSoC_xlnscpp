#include "matmul.h"

#include <stdexcept>
#include <vector>

#include "xlnscpp/xlns16.cpp"
#include "xlnscpp/xlns32.cpp"

namespace {

template <typename XLNSType, typename BatchFromFloatFn, typename MulFn,
          typename AddFn, typename ToFloatFn>
std::vector<float> matmul_with_transposed_rhs_xlns_impl(
    const std::vector<float> &A, const std::vector<float> &B, std::size_t rowsA,
    std::size_t colsA, std::size_t rowsB, std::size_t colsB,
    BatchFromFloatFn batch_from_float, MulFn mul_fn, AddFn add_fn,
    ToFloatFn to_float) {
    if (colsA != colsB) {
        throw std::invalid_argument(
            "Inner dimensions must match to multiply A and B^T.");
    }

    const std::size_t elementsA = rowsA * colsA;
    const std::size_t elementsB = rowsB * colsB;

    std::vector<XLNSType> A_lns(elementsA);
    std::vector<XLNSType> B_lns(elementsB);
    batch_from_float(A.data(), A_lns.data(), elementsA);
    batch_from_float(B.data(), B_lns.data(), elementsB);

    std::vector<float> result(rowsA * rowsB, 0.0f);
    for (std::size_t i = 0; i < rowsA; ++i) {
        for (std::size_t j = 0; j < rowsB; ++j) {
            XLNSType sum = 0;
            bool first_term = true;
            for (std::size_t k = 0; k < colsA; ++k) {
                const std::size_t a_idx = i * colsA + k;
                const std::size_t b_idx = j * colsB + k;
                const XLNSType prod = mul_fn(A_lns[a_idx], B_lns[b_idx]);
                if (first_term) {
                    sum = prod;
                    first_term = false;
                } else {
                    sum = add_fn(sum, prod);
                }
            }
            result[i * rowsB + j] = to_float(sum);
        }
    }
    return result;
}

}

std::vector<float> matmul_with_transposed_rhs_xlns32(
    const std::vector<float> &A, const std::vector<float> &B, std::size_t rowsA,
    std::size_t colsA, std::size_t rowsB, std::size_t colsB) {
    return matmul_with_transposed_rhs_xlns_impl<xlns32>(
        A, B, rowsA, colsA, rowsB, colsB, xlns32_batch_from_float, xlns32_mul,
        xlns32_add, xlns322fp);
}

std::vector<float> matmul_with_transposed_rhs_xlns16(
    const std::vector<float> &A, const std::vector<float> &B, std::size_t rowsA,
    std::size_t colsA, std::size_t rowsB, std::size_t colsB) {
    return matmul_with_transposed_rhs_xlns_impl<xlns16>(
        A, B, rowsA, colsA, rowsB, colsB, xlns16_batch_from_float, xlns16_mul,
        xlns16_add, xlns162fp);
}
