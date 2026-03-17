# Matrix Multiply Backends Demo

This sample compares three CPU implementations of the `A * Bᵀ` matrix product for the 4×2 and 3×2 matrices used in the ggml blog post:

- Plain FP32 math (reference)
- XLNS32 arithmetic
- XLNS16 arithmetic

The standalone program lives in `main.cpp` and calls the helpers exposed through `matmul.h`. Supporting code is split into:

- `src/matmul_fp32.cpp` – baseline float32 multiply and absolute-difference helper
- `src/matmul_xlns.cpp` – templated XLNS backend that wraps `xlnscpp/xlns32.cpp` and `xlnscpp/xlns16.cpp`

## Building and running

```sh
g++ -std=c++17 -I. main.cpp src/matmul_fp32.cpp src/matmul_xlns.cpp -o matmul_example
./matmul_example
```

## Observations

- FP32 and XLNS32 agree to within roughly 1e-5 for every element, showing that the 32-bit LNS path maintains float fidelity on this case.
- XLNS16 deviates by up to ≈1.2 on the same data. The largest errors appear on rows containing the biggest dynamic range, highlighting the precision loss introduced by the 16-bit logarithmic mantissa.
- The absolute-difference heatmaps printed by the program quantify these gaps directly:
  - `|FP32 - XLNS32|` stays at micro-scale.
  - `|FP32 - XLNS16|` amplifies into the 1e-1–1e0 range.
  - `|XLNS32 - XLNS16|` mirrors the FP32 vs XLNS16 discrepancy, confirming XLNS32 as a reliable reference for reduced-precision experiments.

### Full results

All values below are printed directly by `./matmul_example` using the ggml sample matrices.

```
FP32 result (A * B^T):
   60.000000   90.000000   42.000000
   55.000000   54.000000   29.000000
   50.000000   54.000000   28.000000
  110.000000  126.000000   64.000000

XLNS32 result (A * B^T):
   59.999996   89.999992   41.999996
   54.999989   53.999992   28.999996
   49.999996   54.000000   27.999998
  109.999985  126.000000   63.999996

XLNS16 result (A * B^T):
   59.327332   89.534698   41.950760
   54.698807   53.237652   29.028034
   49.888142   53.237652   27.647221
  108.806808  125.937355   63.654362

|FP32 - XLNS32|:
    0.000004    0.000008    0.000004
    0.000011    0.000008    0.000004
    0.000004    0.000000    0.000002
    0.000015    0.000000    0.000004

|FP32 - XLNS16|:
    0.672668    0.465302    0.049240
    0.301193    0.762348    0.028034
    0.111858    0.762348    0.352779
    1.193192    0.062645    0.345638

|XLNS32 - XLNS16|:
    0.672665    0.465294    0.049236
    0.301182    0.762341    0.028038
    0.111855    0.762348    0.352777
    1.193176    0.062645    0.345634
```

## Next steps

- Automate compilation with a simple Makefile or CMake configuration.
- Run the three backends over random matrices (including negative and zero entries) to map the XLNS16 error distribution.
