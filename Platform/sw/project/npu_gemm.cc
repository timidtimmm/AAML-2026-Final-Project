#include "npu_gemm.h"

#include <stddef.h>
#include <string.h>

#include "cbo.h"
#include "op_profiler.h"
#include "perf.h"
#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"

#include "npu_hw.h"
#include "fast_ops.h"
#include "bert_plan.h"

// The model flatbuffer (constant weights). Weak: absent in host builds.
extern "C" const uint8_t g_model[] __attribute__((weak));
extern "C" const int g_model_len __attribute__((weak));

// 1: X row sums for BatchMatMul come from the NPU (RUN with W = all ones,
// needs the NPU.v that has RUN rs1[17]); 0: computed by the CPU.
#ifndef NPU_HW_ROWSUM
#define NPU_HW_ROWSUM 1
#endif

// 1: LOAD_W of tile t+2 is issued right after RUN(t+1), so it overlaps the
// computation of tile t+1 and the readback of tile t; 0: LOAD_W(t+1) is
// issued just before RUN(t+1).
#ifndef NPU_W_PREFETCH
#define NPU_W_PREFETCH 1
#endif

namespace {

constexpr int kLanes = 16;
constexpr int kXWords = 32768;   // X_mem
constexpr int kMaxKw = 512;      // W_mem rows per lane
constexpr int kMaxRows = 255;    // C_mem rows per bank (one is used by the all-ones row)

// Re-packed copies for rows that are not 4-byte multiples / not aligned
// (e.g. the attention "x V" BatchMatMul with K = 125).
constexpr int kPackBytes = 65536;
alignas(32) int8_t x_pack[kPackBytes];
alignas(32) int8_t w_pack[kPackBytes];
uint32_t half_buf[4 * (kMaxRows + 1)];   // one tile's 16 bytes per row, until the next tile
#if !NPU_HW_ROWSUM
int32_t x_rowsum[kMaxRows + 1];
#endif


// rows x K  ->  rows x Kp (zero padded), 4-byte aligned.
// The source rows are usually not word aligned (K = 125), where memcpy falls
// back to a byte loop. Each destination word is built from the two aligned
// source words it straddles instead; the bytes are the same. The last row
// uses memcpy so nothing past the end of src is read.
const int8_t* pack_rows(const int8_t* src, int rows, int K, int Kp, int8_t* dst) {
  npu_hw::zero_lines(dst, (size_t)rows * Kp);   // whole lines are overwritten below
  const int full = K / 4, rem = K % 4, Kw = Kp / 4;
  for (int r = 0; r < rows; ++r) {
    const int8_t* s = src + (size_t)r * K;
    uint32_t* d = reinterpret_cast<uint32_t*>(dst + (size_t)r * Kp);
    const unsigned off = (uintptr_t)s & 3;
    if (r == rows - 1 || off == 0) {
      memcpy(d, s, K);
      for (int k = K; k < Kp; ++k) dst[(size_t)r * Kp + k] = 0;
      continue;
    }
    // off != 0 and another row follows, so reading up to 4 bytes past the
    // end of this row stays inside src
    const uint32_t* a = reinterpret_cast<const uint32_t*>(s - off);
    const unsigned lo = 8 * off, hi = 32 - lo;
    uint32_t w0 = a[0];
    int i = 0;
    for (; i < full; ++i) {
      const uint32_t w1 = a[i + 1];
      d[i] = (w0 >> lo) | (w1 << hi);
      w0 = w1;
    }
    if (rem) {
      const uint32_t w = (w0 >> lo) | (a[i + 1] << hi);
      d[i++] = w & ((1u << (8 * rem)) - 1u);
    }
    for (; i < Kw; ++i) d[i] = 0;
  }
  return dst;
}


using npu_hw::after_mem_idle;
using npu_hw::clean_range;
inline uint32_t npu(uint32_t f3, uintptr_t a, uintptr_t b) { return npu_hw::op(f3, a, b); }

}  // namespace

GemmColSums& gemm_colsums() {
  static GemmColSums c = {-1, -1, 0, 0, nullptr, {0}, {0}, 0, 0};
  return c;
}

namespace {
// x ^ 0x80 per byte, split into the even / odd byte lanes
bool g_padded;   // npu_gemm_s8_padded: rows already Kp bytes, padding zero

inline void colsum_add(uint32_t w, uint32_t& e, uint32_t& o) {
  const uint32_t u = w ^ 0x80808080u;
  e += u & 0x00ff00ffu;
  o += (u >> 8) & 0x00ff00ffu;
}
}  // namespace

static bool npu_gemm_impl(const int8_t* W, int N, const int8_t* X, int M, int K,
                          int32_t w_off, int32_t x_off, const int32_t* bias,
                          int32_t mult, int shift, int32_t out_off,
                          int32_t act_min, int32_t act_max, int8_t* out) {
  fastops::LazyFlush();   // (FullyConnected has already taken its input)
  if (M <= 0 || N <= 0 || K <= 0) return false;
  const int Kp = (K + 7) & ~7;   // row length in bytes as the NPU sees it (RUN reads word pairs)
  const int Kw = Kp / 4;
  if (Kw > kMaxKw) return false;

  // Rows must be 4-byte aligned for the NPU's word reads.
  const bool x_ok = (g_padded || K == Kp) && (((uintptr_t)X & 3) == 0);
  const bool w_ok = (g_padded || K == Kp) && (((uintptr_t)W & 3) == 0);
  if (!x_ok && M * Kp > kPackBytes) return false;
  if (!w_ok && N * Kp > kPackBytes) return false;
#if !NPU_HW_ROWSUM
  if (w_off != 0 && M > kMaxRows) return false;
#endif

  // M per pass: fits X_mem and C_mem (C also keeps the all-ones row)
  int m_step = kXWords / Kw - 1;   // keep (rows + all-ones row) * Kw within X_mem
  if (m_step > kMaxRows - 1) m_step = kMaxRows - 1;

  const int8_t* Xp = x_ok ? X : pack_rows(X, M, K, Kp, x_pack);
  const int8_t* Wp = w_ok ? W : pack_rows(W, N, K, Kp, w_pack);
  clean_range(Xp, (size_t)M * Kp);
  // Weights inside the model flatbuffer are never written by the CPU, so the
  // D-cache can hold no dirty copy of them: no need to clean (FC weights).
  const bool w_const = w_ok && g_model != nullptr &&
                       (const uint8_t*)W >= g_model &&
                       (const uint8_t*)W + (size_t)N * Kp <= g_model + g_model_len;
  if (!w_const) clean_range(Wp, (size_t)N * Kp);

#if !NPU_HW_ROWSUM
  if (w_off != 0) {   // row sums of X (only BatchMatMul has a weight zero point)
    for (int m = 0; m < M; ++m) {
      int32_t s = 0;
      for (int k = 0; k < K; ++k) s += X[m * K + k];
      x_rowsum[m] = s;
    }
  }
#endif
  // G2: this output's column sums are wanted by a later single-row GEMV
  GemmColSums* cs = nullptr;
  if (NPU_GEMM_COLSUM && (N % kLanes) == 0 && N <= 512 && M <= 257) {
    const int cons = bertplan::OutputIsGemvRhsVia(out);
    if (cons >= 0) {
      cs = &gemm_colsums();
      cs->op = -1;   // valid only once complete
      for (int w = 0; w < N / 4; ++w) cs->ev[w] = cs->od[w] = 0;
      cs->buf = out;
      cs->rows = M;
      cs->n = N;
    }
  }
  // Where element (m, n) goes: obase + (n / oD) * ohs + m * ors + n % oD.
  // Normally out + m * N + n. Two fusions write a following TRANSPOSE's
  // result instead (bert_plan.h):
  //   FC -> RESHAPE -> TRANSPOSE: into the TRANSPOSE's output, head-major
  //   BATCH_MATMUL head -> TRANSPOSE: into the BMM's own output, token-major
  int8_t* obase = out;
  int oD = N, ohs = 0, ors = N;
  bool fused = false, fused_bmm = false;   // (obase may even equal out)
  if (!cs) {
    int D, hs, rs;
    if (int8_t* d = bertplan::FcWritesTransposed(out, M, N, &D, &hs)) {
      obase = d;
      oD = ors = D;
      ohs = hs;
      fused = true;
    } else if (int8_t* d2 = bertplan::BmmWritesTransposed(out, M, N, &rs)) {
      obase = d2;
      ors = rs;
      fused_bmm = true;
    }
  }
  auto at = [&](int m, int n) {
    return obase + (size_t)(n / oD) * ohs + (size_t)m * ors + n % oD;
  };
  const int32_t kxw = K * w_off * x_off;
  const uint32_t ones = (x_off != 0) ? 1u : 0u;   // need sum_k W[n][k]
  const bool use_wb = NPU_AXI_WB && !cs && (N % 4 == 0) && (ors % 4 == 0) &&
                      (ohs % 4 == 0) && (oD % kLanes == 0 || N <= oD) &&
                      (((uintptr_t)obase & 3) == 0);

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
    if (w_off != 0) {   // per-row term w_off * sum_k X[m][k]
#if NPU_HW_ROWSUM
      npu(NPU_RUN, (uintptr_t)mc | (1u << 17), Kw);   // W = all ones: C[.][m] = sum_k X[m][k]
      for (int m = 0; m < mc; ++m)
        npu(NPU_SET, 0x1000u | (uint32_t)m,
            (uint32_t)(w_off * (int32_t)npu(NPU_READ_C, (uintptr_t)m, 0)));
#else
      for (int m = 0; m < mc; ++m)
        npu(NPU_SET, 0x1000u | (uint32_t)m, (uint32_t)(w_off * x_rowsum[m0 + m]));
#endif
    }

    // Tiles of 16 output channels, double-buffered: tile t uses W bank and
    // C bank (t & 1). LOAD_W and RUN return at once and run in the background;
    // the NPU itself holds back an instruction whose bank is still busy. So
    // while the NPU loads and computes tile t+1, the CPU reads tile t.
    const int tiles = (N + kLanes - 1) / kLanes;
    // whole-line output writes (see below): rows a multiple of 32 bytes apart
    const bool pairable = NPU_CBO_ZERO && (oD % 32) == 0 && (ors % 32) == 0 &&
                          mc <= kMaxRows && (((uintptr_t)obase) & 15) == 0;
    bool pending_half = false;
    auto load_w = [&](int t) {
      const int n0 = t * kLanes;
      const int nl = (N - n0 < kLanes) ? N - n0 : kLanes;
      const uint32_t b = (uint32_t)(t & 1);
      npu(NPU_LOAD_W, (uintptr_t)(Wp + (size_t)n0 * Kp),
          ((uintptr_t)nl << 16) | Kw | (b << 24));
    };
    auto run = [&](int t) {
      const uint32_t b = (uint32_t)(t & 1);
      npu(NPU_RUN, (uintptr_t)mc | (ones << 16) | (b << 18) | (b << 19), Kw);
    };
#if NPU_W_PREFETCH
    // W of tile t+2 is loaded while tile t+1 runs and tile t is read back:
    // its bank is free as soon as RUN(t) is done, which is when RUN(t+1) is
    // accepted.
    load_w(0);
    run(0);
    if (tiles > 1) load_w(1);
#else
    load_w(0);
    run(0);
#endif
    if (m0 == 0 && use_wb) {
      if (!fused && !fused_bmm) {
        npu_hw::inval_for_wb(obase, (size_t)M * N);
      } else if (fused) {
        for (int h = 0; h < N / oD; ++h)
          npu_hw::inval_for_wb(obase + (size_t)h * ohs, (size_t)M * oD);
      } else {
        for (int m = 0; m < M; ++m)
          npu_hw::inval_for_wb(obase + (size_t)m * ors, (size_t)N);
      }
      (void)npu(NPU_SET, 0xA001, npu_hw::mem_idle_barrier((uintptr_t)ors));
    }
    for (int t = 0; t < tiles; ++t) {
      const int n0 = t * kLanes;
      const int nl = (N - n0 < kLanes) ? N - n0 : kLanes;
      const uint32_t bank = (uint32_t)(t & 1) << 9;
#if NPU_W_PREFETCH
      if (t + 1 < tiles) run(t + 1);      // waits for RUN(t) to finish
      if (t + 2 < tiles) load_w(t + 2);   // into the bank RUN(t) used
#else
      if (t + 1 < tiles) { load_w(t + 1); run(t + 1); }   // waits for RUN(t) to finish
#endif

      // per output channel: bias + x_off * sum_k W[n][k] + K * w_off * x_off
      for (int l = 0; l < nl; ++l) {
        int32_t c = kxw;
        if (bias) c += bias[n0 + l];
        if (ones) c += x_off * (int32_t)npu(NPU_READ_C, (uintptr_t)mc | bank, l);
        npu(NPU_SET, (uint32_t)l, (uint32_t)c);
      }

      // the NPU requantizes row by row into its FIFO; stream to DDR via AXI4 WB
      // when aligned, else read 4 int8 per instruction over CPU FIFO.
      const int groups = (nl + 3) >> 2;
      if (use_wb) {
        npu_hw::wb_setup(at(m0, n0), (uint32_t)ors, (uint32_t)groups, (uint32_t)mc);
        npu(NPU_READ_Q, (uintptr_t)mc | bank, (uintptr_t)groups);
        npu(NPU_VEC, 2, 0);   // drain QSTART + AXI WB while RUN(t+1) / LOAD_W(t+2) run
        continue;
      }
      // Tile t writes 16 bytes of each row. Rows are N (512 / 2048) bytes
      // apart, so the 125 rows of a tile fall into few cache sets and a half
      // written line is usually evicted before the next tile writes the other
      // half (then read back from DDR). Instead: when this tile starts a
      // 32-byte line and the next tile ends it, keep this tile's 16 bytes per
      // row in a small buffer and let the next tile write the whole line once
      // (cbo.zero, 8 stores).
      if (pairable) {
        const uintptr_t a0 = (uintptr_t)at(m0, n0);
        const bool first = nl == kLanes && (a0 & 31) == 0 && n0 % oD + 2 * kLanes <= oD;
        const bool second = nl == kLanes && (a0 & 31) == 16 && pending_half;
        if (first) {
          npu(NPU_READ_Q, (uintptr_t)mc | bank, 4u);   // QSTART
          if (cs) {
            uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            for (int m = 0; m < mc; ++m) {
              uint32_t* h = half_buf + 4 * m;
              h[0] = npu(NPU_VEC, 1, 0); colsum_add(h[0], e0, o0);
              h[1] = npu(NPU_VEC, 1, 0); colsum_add(h[1], e1, o1);
              h[2] = npu(NPU_VEC, 1, 0); colsum_add(h[2], e2, o2);
              h[3] = npu(NPU_VEC, 1, 0); colsum_add(h[3], e3, o3);
            }
            const int w0 = n0 / 4;
            cs->ev[w0] += e0; cs->ev[w0 + 1] += e1; cs->ev[w0 + 2] += e2; cs->ev[w0 + 3] += e3;
            cs->od[w0] += o0; cs->od[w0 + 1] += o1; cs->od[w0 + 2] += o2; cs->od[w0 + 3] += o3;
          } else
          for (int m = 0; m < mc; ++m) {
            uint32_t* h = half_buf + 4 * m;
            h[0] = npu(NPU_VEC, 1, 0);
            h[1] = npu(NPU_VEC, 1, 0);
            h[2] = npu(NPU_VEC, 1, 0);
            h[3] = npu(NPU_VEC, 1, 0);
          }
          npu(NPU_VEC, 2, 0);   // STOP
          pending_half = true;
          continue;
        }
        if (second) {
          npu(NPU_READ_Q, (uintptr_t)mc | bank, 4u);   // QSTART
          uint32_t* o = reinterpret_cast<uint32_t*>(at(m0, n0) - kLanes);
          const int stride = ors / 4;
          if (cs) {
            uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
            for (int m = 0; m < mc; ++m, o += stride) {
              const uint32_t* h = half_buf + 4 * m;
              npu_hw::cbo_zero_line(o);
              o[0] = h[0];
              o[1] = h[1];
              o[2] = h[2];
              o[3] = h[3];
              const uint32_t r4 = npu(NPU_VEC, 1, 0); o[4] = r4; colsum_add(r4, e0, o0);
              const uint32_t r5 = npu(NPU_VEC, 1, 0); o[5] = r5; colsum_add(r5, e1, o1);
              const uint32_t r6 = npu(NPU_VEC, 1, 0); o[6] = r6; colsum_add(r6, e2, o2);
              const uint32_t r7 = npu(NPU_VEC, 1, 0); o[7] = r7; colsum_add(r7, e3, o3);
            }
            const int w0 = n0 / 4;
            cs->ev[w0] += e0; cs->ev[w0 + 1] += e1; cs->ev[w0 + 2] += e2; cs->ev[w0 + 3] += e3;
            cs->od[w0] += o0; cs->od[w0 + 1] += o1; cs->od[w0 + 2] += o2; cs->od[w0 + 3] += o3;
          } else
          for (int m = 0; m < mc; ++m, o += stride) {
            const uint32_t* h = half_buf + 4 * m;
            npu_hw::cbo_zero_line(o);
            o[0] = h[0];
            o[1] = h[1];
            o[2] = h[2];
            o[3] = h[3];
            o[4] = npu(NPU_VEC, 1, 0);
            o[5] = npu(NPU_VEC, 1, 0);
            o[6] = npu(NPU_VEC, 1, 0);
            o[7] = npu(NPU_VEC, 1, 0);
          }
          npu(NPU_VEC, 2, 0);   // STOP
          pending_half = false;
          continue;
        }
      }
      pending_half = false;
      npu(NPU_READ_Q, (uintptr_t)mc | bank, (uintptr_t)groups);   // QSTART
      if (cs) {   // G2 (full tiles only: N is a multiple of 16)
        uint32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, o0 = 0, o1 = 0, o2 = 0, o3 = 0;
        const bool al = (((uintptr_t)(out + (size_t)m0 * N + n0)) & 3) == 0;
        for (int m = 0; m < mc; ++m) {
          int8_t* o = out + (size_t)(m0 + m) * N + n0;
          const uint32_t w0 = npu(NPU_VEC, 1, 0), w1 = npu(NPU_VEC, 1, 0);
          const uint32_t w2 = npu(NPU_VEC, 1, 0), w3 = npu(NPU_VEC, 1, 0);
          if (al) {
            uint32_t* q = reinterpret_cast<uint32_t*>(o);
            q[0] = w0; q[1] = w1; q[2] = w2; q[3] = w3;
          } else {
            for (int j = 0; j < 4; ++j) {
              o[j] = (int8_t)(w0 >> (8 * j)); o[4 + j] = (int8_t)(w1 >> (8 * j));
              o[8 + j] = (int8_t)(w2 >> (8 * j)); o[12 + j] = (int8_t)(w3 >> (8 * j));
            }
          }
          colsum_add(w0, e0, o0); colsum_add(w1, e1, o1);
          colsum_add(w2, e2, o2); colsum_add(w3, e3, o3);
        }
        const int wi = n0 / 4;
        cs->ev[wi] += e0; cs->ev[wi + 1] += e1; cs->ev[wi + 2] += e2; cs->ev[wi + 3] += e3;
        cs->od[wi] += o0; cs->od[wi + 1] += o1; cs->od[wi + 2] += o2; cs->od[wi + 3] += o3;
        npu(NPU_VEC, 2, 0);   // STOP
        continue;
      }
      for (int m = 0; m < mc; ++m) {
        int8_t* o = at(m0 + m, n0);
        for (int g = 0; g < groups; ++g) {
          const uint32_t w = npu(NPU_VEC, 1, 0);
          int8_t* q = o + 4 * g;
          if (4 * g + 4 <= nl && ((uintptr_t)q & 3) == 0) {
            *reinterpret_cast<uint32_t*>(q) = w;
          } else {
            const int cnt = nl - 4 * g < 4 ? nl - 4 * g : 4;
            for (int j = 0; j < cnt; ++j) q[j] = (int8_t)(w >> (8 * j));
          }
        }
      }
      npu(NPU_VEC, 2, 0);   // STOP
    }
  }
  if (fused) {
    bertplan::FcTransposedDone(obase, (size_t)M * N);
#if FASTOPS_VERIFY
    // host check: also write the normal output, which the reference FC compares
    const int8_t* k = bertplan::FusedKeep();
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n)
        out[(size_t)m * N + n] = k[(size_t)(n / oD) * ohs + (size_t)m * oD + n % oD];
#endif
  }
  if (fused_bmm) {
#if FASTOPS_VERIFY
    // host check: obase is a shadow copy; also write the normal output
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < N; ++n) out[(size_t)m * N + n] = at(m, n)[0];
#endif
    bertplan::BmmTransposedHead();
  }
  if (cs && cs->buf == out) {
    cs->op = bertplan::OutputIsGemvRhsVia(out);
    cs->inf = bertplan::GetStats().inferences;
    ++cs->captured;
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

bool npu_gemm_s8_padded(const int8_t* W, int N, const int8_t* X, int M, int K,
                        int32_t w_off, int32_t x_off, const int32_t* bias,
                        int32_t mult, int shift, int32_t out_off,
                        int32_t act_min, int32_t act_max, int8_t* out) {
  g_padded = true;
  const bool ok = npu_gemm_s8(W, N, X, M, K, w_off, x_off, bias, mult, shift, out_off,
                              act_min, act_max, out);
  g_padded = false;
  return ok;
}

PvPad& pv_pad() {
  static PvPad p = {nullptr, nullptr, false, 0};
  return p;
}
