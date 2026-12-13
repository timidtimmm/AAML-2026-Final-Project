#include "npu_gemm.h"

#include <stddef.h>
#include <string.h>

#include "cbo.h"
#include "op_profiler.h"
#include "perf.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"

// NPU instructions (see Platform/hw/srcs/NPU.v)
#define NPU_LOAD_X 1   // rs1 = addr, rs2 = words
#define NPU_LOAD_W 2   // rs1 = addr, rs2 = (lanes << 16) | Kw
#define NPU_RUN    3   // rs1 = M | (ones << 16), rs2 = Kw
#define NPU_READ_C 4   // rs1 = m, rs2 = lane
#define NPU_READ_Q 5   // rs1 = m, rs2 = group -> 4 requantized int8 (lanes 4g..4g+3)
#define NPU_SET    6   // rs1 = selector, rs2 = value

namespace {

constexpr int kLanes = 16;
constexpr int kXWords = 65536;   // X_mem
constexpr int kMaxKw = 512;      // W_mem rows per lane
constexpr int kMaxRows = 511;    // C_mem rows (one is used by the all-ones row)
constexpr uintptr_t kLine = 32;  // D-cache line

// Re-packed copies for rows that are not 4-byte multiples / not aligned
// (e.g. the attention "x V" BatchMatMul with K = 125).
constexpr int kPackBytes = 65536;
alignas(32) int8_t x_pack[kPackBytes];
alignas(32) int8_t w_pack[kPackBytes];
int32_t x_rowsum[kMaxRows];

// The NPU reads DDR directly: write back anything the CPU still has dirty in the D-cache.
void clean_range(const void* p, size_t bytes) {
  uintptr_t a = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  for (; a < end; a += kLine) cbo_clean((const void*)a);
}

// rows x K  ->  rows x Kp (zero padded), 4-byte aligned
const int8_t* pack_rows(const int8_t* src, int rows, int K, int Kp, int8_t* dst) {
  for (int r = 0; r < rows; ++r) {
    memcpy(dst + r * Kp, src + r * K, K);
    for (int k = K; k < Kp; ++k) dst[r * Kp + k] = 0;
  }
  return dst;
}

// The core retires loads/stores/CBOs as soon as they are dispatched, so the
// last cbo.clean may still be writing back when the next NPU instruction starts
// its AXI reads. This load cannot be admitted until that CBO has finished, and
// its (zeroed) value is folded into the NPU operand, so the NPU instruction
// also waits for the load: after this, everything cleaned is in DDR.
inline uintptr_t after_mem_idle(const volatile void* p, uintptr_t v) {
#if defined(__riscv)
  uint32_t t = *(const volatile uint32_t*)p;
  __asm__ volatile("and %0, %0, zero\n\tor %1, %1, %0" : "+r"(t), "+r"(v));
#else
  (void)p;
#endif
  return v;
}

inline uint32_t npu(uint32_t f3, uintptr_t a, uintptr_t b) {
  switch (f3) {  // funct3 has to be a compile-time constant in the instruction
    case NPU_LOAD_X: return cfu_raw_op(NPU_LOAD_X, 0, a, b);
    case NPU_LOAD_W: return cfu_raw_op(NPU_LOAD_W, 0, a, b);
    case NPU_RUN:    return cfu_raw_op(NPU_RUN, 0, a, b);
    case NPU_READ_Q: return cfu_raw_op(NPU_READ_Q, 0, a, b);
    case NPU_SET:    return cfu_raw_op(NPU_SET, 0, a, b);
    default:         return cfu_raw_op(NPU_READ_C, 0, a, b);
  }
}

}  // namespace

static bool npu_gemm_impl(const int8_t* W, int N, const int8_t* X, int M, int K,
                          int32_t w_off, int32_t x_off, const int32_t* bias,
                          int32_t mult, int shift, int32_t out_off,
                          int32_t act_min, int32_t act_max, int8_t* out) {
  if (M <= 0 || N <= 0 || K <= 0) return false;
  const int Kp = (K + 3) & ~3;   // row length in bytes as the NPU sees it
  const int Kw = Kp / 4;
  if (Kw > kMaxKw) return false;

  // Rows must be 4-byte aligned for the NPU's word reads.
  const bool x_ok = (K == Kp) && (((uintptr_t)X & 3) == 0);
  const bool w_ok = (K == Kp) && (((uintptr_t)W & 3) == 0);
  if (!x_ok && M * Kp > kPackBytes) return false;
  if (!w_ok && N * Kp > kPackBytes) return false;
  // Row sums of X are only needed when W has a zero point (BatchMatMul).
  if (w_off != 0 && M > kMaxRows) return false;

  // M per pass: fits X_mem and C_mem (C also keeps the all-ones row)
  int m_step = kXWords / Kw;
  if (m_step > kMaxRows - 1) m_step = kMaxRows - 1;

  const int8_t* Xp = x_ok ? X : pack_rows(X, M, K, Kp, x_pack);
  const int8_t* Wp = w_ok ? W : pack_rows(W, N, K, Kp, w_pack);
  clean_range(Xp, (size_t)M * Kp);
  clean_range(Wp, (size_t)N * Kp);

  if (w_off != 0) {
    for (int m = 0; m < M; ++m) {
      int32_t s = 0;
      for (int k = 0; k < K; ++k) s += X[m * K + k];
      x_rowsum[m] = s;
    }
  }
  const int32_t kxw = K * w_off * x_off;
  const uint32_t ones = (x_off != 0) ? 1u : 0u;   // need sum_k W[n][k]

  // requantization runs on the NPU (READ_Q)
  npu(NPU_SET, 0x2000, (uint32_t)mult);
  npu(NPU_SET, 0x2001, (uint32_t)shift);
  npu(NPU_SET, 0x2002, (uint32_t)out_off);
  npu(NPU_SET, 0x2003, (uint32_t)act_min);
  npu(NPU_SET, 0x2004, (uint32_t)act_max);
  npu(NPU_SET, 0x2005, w_off != 0 ? 1u : 0u);

  for (int m0 = 0; m0 < M; m0 += m_step) {
    const int mc = (M - m0 < m_step) ? M - m0 : m_step;
    npu(NPU_LOAD_X, after_mem_idle(Xp, (uintptr_t)(Xp + (size_t)m0 * Kp)),
        (uintptr_t)(mc * Kw));
    if (w_off != 0)   // per-row term w_off * sum_k X[m][k]
      for (int m = 0; m < mc; ++m)
        npu(NPU_SET, 0x1000u | (uint32_t)m, (uint32_t)(w_off * x_rowsum[m0 + m]));

    for (int n0 = 0; n0 < N; n0 += kLanes) {
      const int nl = (N - n0 < kLanes) ? N - n0 : kLanes;
      npu(NPU_LOAD_W, (uintptr_t)(Wp + (size_t)n0 * Kp), ((uintptr_t)nl << 16) | Kw);
      npu(NPU_RUN, (uintptr_t)mc | (ones << 16), Kw);

      // per output channel: bias + x_off * sum_k W[n][k] + K * w_off * x_off
      for (int l = 0; l < nl; ++l) {
        int32_t c = kxw;
        if (bias) c += bias[n0 + l];
        if (ones) c += x_off * (int32_t)npu(NPU_READ_C, mc, l);
        npu(NPU_SET, (uint32_t)l, (uint32_t)c);
      }

      // read back 4 finished int8 outputs per instruction
      const int groups = (nl + 3) >> 2;
      for (int m = 0; m < mc; ++m) {
        int8_t* o = out + (size_t)(m0 + m) * N + n0;
        for (int g = 0; g < groups; ++g) {
          const uint32_t w = npu(NPU_READ_Q, (uintptr_t)m, (uintptr_t)g);
          int8_t* q = o + 4 * g;
          if (4 * g + 4 <= nl && ((uintptr_t)q & 3) == 0) {
            *reinterpret_cast<uint32_t*>(q) = w;
          } else {
            const int cnt = nl - 4 * g < 4 ? nl - 4 * g : 4;
            for (int j = 0; j < cnt; ++j) q[j] = (int8_t)(w >> (8 * j));
          }
        }
      }
    }
  }
  return true;
}

bool npu_gemm_s8(const int8_t* W, int N, const int8_t* X, int M, int K,
                 int32_t w_off, int32_t x_off, const int32_t* bias,
                 int32_t mult, int shift, int32_t out_off,
                 int32_t act_min, int32_t act_max, int8_t* out) {
#if defined(OP_PROFILE) && OP_PROFILE
  // Measurement only: total cycles spent in the NPU path (timestamps are taken
  // only here, never right after an NPU instruction).
  const uint64_t t0 = perf_get_mcycle64();
  const bool ok = npu_gemm_impl(W, N, X, M, K, w_off, x_off, bias, mult, shift,
                                out_off, act_min, act_max, out);
  g_npu_cycles += perf_get_mcycle64() - t0;
  g_npu_calls++;
  return ok;
#else
  return npu_gemm_impl(W, N, X, M, K, w_off, x_off, bias, mult, shift, out_off,
                       act_min, act_max, out);
#endif
}
