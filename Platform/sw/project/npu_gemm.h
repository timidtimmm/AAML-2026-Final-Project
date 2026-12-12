#ifndef PLATFORM_SW_PROJECT_NPU_GEMM_H_
#define PLATFORM_SW_PROJECT_NPU_GEMM_H_

#include <stdint.h>

// INT8 GEMM on the NPU (used by FullyConnected and BatchMatMul):
//
//   acc[m][n]  = sum_k (W[n][k] + w_off) * (X[m][k] + x_off)        (k contiguous in memory)
//   out[m*N+n] = clamp(MultiplyByQuantizedMultiplier(acc + bias[n], mult, shift) + out_off,
//                      act_min, act_max)
//
// The NPU computes the raw sum_k W*X; the offset terms come from row sums
// (sum_k W[n][k] comes from the NPU's extra all-ones row), so the result is
// bit-exact with the TFLM reference kernels.
// Returns false (and writes nothing) if the shape does not fit; the caller
// then falls back to the reference loop.
bool npu_gemm_s8(const int8_t* W, int N, const int8_t* X, int M, int K,
                 int32_t w_off, int32_t x_off, const int32_t* bias,
                 int32_t mult, int shift, int32_t out_off,
                 int32_t act_min, int32_t act_max, int8_t* out);

#endif  // PLATFORM_SW_PROJECT_NPU_GEMM_H_
