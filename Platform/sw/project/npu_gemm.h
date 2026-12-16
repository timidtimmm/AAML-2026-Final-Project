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

// Column sums of a GEMM output, captured while it is read back (G2). Filled
// when the output feeds a single-row BATCH_MATMUL as its RHS (the A-layer
// P*V, where every P is equal and only the column sums of V are needed);
// that BATCH_MATMUL (op index `op`, same inference `inf`) uses them instead of
// reading V back. Lanes as in GemvRowInt8: ev = bytes 0/2, od = bytes 1/3 of
// each word, each byte biased by +128.
#ifndef NPU_GEMM_COLSUM
#define NPU_GEMM_COLSUM 1
#endif
struct GemmColSums {
  int op, inf, rows, n;
  const int8_t* buf;
  uint32_t ev[128], od[128];
  long captured, used;   // statistics (host prints them)
};
GemmColSums& gemm_colsums();

#endif  // PLATFORM_SW_PROJECT_NPU_GEMM_H_
