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

constexpr int kLanes = 24;
constexpr int kXWords = 65536;   // Unified X_mem (256 KiB)
constexpr int kMaxKw = 512;      // W_mem rows per lane
constexpr int kMaxRows = 255;    // C_mem rows per bank (one is used by the all-ones row)

// Re-packed copies for rows that are not 4-byte multiples / not aligned
// (e.g. the attention "x V" BatchMatMul with K = 125).
constexpr int kPackBytes = 65536;
alignas(32) int8_t x_pack[kPackBytes];
alignas(32) int8_t w_pack[kPackBytes];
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
  static GemmColSums c = {-1, -1, 0, 0, nullptr, {0}, {0}, {0}, false, 0, 0};
  return c;
}

namespace {
// Which columns of the last ReLU output are not all zero point (-128).
struct AliveCols {
  const int8_t* buf;
  int op, inf, rows, n;     // op: the FC that reads buf (-1: not valid)
  uint32_t bm[64];
};
AliveCols g_alive = {nullptr, -1, 0, 0, 0, {0}};
}  // namespace

static bool npu_gemm_impl(const int8_t* W, int N, const int8_t* X, int M, int K,
                          int32_t w_off, int32_t x_off, const int32_t* bias,
                          int32_t mult, int shift, int32_t out_off,
                          int32_t act_min, int32_t act_max, int8_t* out,
                          bool allow_chain = true) {
  fastops::LazyFlush();   // (FullyConnected has already taken its input)
  if (M <= 0 || N <= 0 || K <= 0) return false;
  const int Kp = (K + 7) & ~7;   // row length in bytes as the NPU sees it (RUN reads word pairs)
  const int Kw = Kp / 4;
  if (Kw > kMaxKw) return false;

  // Rows must be 4-byte aligned for the NPU's word reads.
  const bool x_ok = (K == Kp) && (((uintptr_t)X & 3) == 0);
  const bool w_ok = (K == Kp) && (((uintptr_t)W & 3) == 0);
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
  // Weights inside the model flatbuffer are never written by the CPU, so the
  // D-cache can hold no dirty copy of them: no need to clean (FC weights).
  const bool w_const = w_ok && g_model != nullptr &&
                       (const uint8_t*)W >= g_model &&
                       (const uint8_t*)W + (size_t)N * Kp <= g_model + g_model_len;
  const int x_words = M * Kw;
  npu_hw::XmemCache& xc = npu_hw::xmem_cache();
  const bool x_reuse = x_ok && (w_off == 0) && (M <= m_step) && w_const &&
                       xc.valid && xc.ptr == Xp && xc.words == x_words;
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
  if (NPU_GEMM_COLSUM && (N % 4) == 0 && N <= 512 && M <= 257) {
    const int cons = bertplan::OutputIsGemvRhsVia(out);
    if (cons >= 0) {
      cs = &gemm_colsums();
      cs->op = -1;   // valid only once complete
      cs->direct = false;
      for (int w = 0; w < N / 4; ++w) cs->ev[w] = cs->od[w] = 0;
      for (int w = 0; w < N; ++w) cs->sum[w] = 0;
      cs->buf = out;
      cs->rows = M;
      cs->n = N;
    }
  }
  // The next op is an FC that can skip columns of this output: ask the NPU which
  // output channels were ever different from -128.
  const int skip_op = NPU_FC_SKIP ? bertplan::OutputFeedsSkipFc(out, N) : -1;
  g_alive.op = -1;   // valid only once complete
  if (skip_op >= 0) memset(g_alive.bm, 0, sizeof(g_alive.bm));
  auto take_alive = [&](int n0) {
    const uint32_t a = npu(NPU_READ_C, 1u << 10, 31);
    const int w = n0 >> 5, s = n0 & 31;
    g_alive.bm[w] |= a << s;
    if (s > 32 - kLanes && w + 1 < 64) g_alive.bm[w + 1] |= a >> (32 - s);
  };
  // Where element (m, n) goes: obase + (n / oD) * ohs + m * ors + n % oD.
  // Normally out + m * N + n. Two fusions write a following TRANSPOSE's
  // result instead (bert_plan.h):
  //   FC -> RESHAPE -> TRANSPOSE: into the TRANSPOSE's output, head-major
  //   BATCH_MATMUL head -> TRANSPOSE: into the BMM's own output, token-major
  int8_t* obase = out;
  int oD = N, ohs = 0, ors = N;
  bool fused = false, fused_bmm = false, fused_chain = false;   // (obase may even equal out)
  const uint8_t* qlut = nullptr;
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
    } else if (allow_chain) {
      int crs = 0;
      if (int8_t* d3 = bertplan::BmmFusesChain(out, M, N, &crs, &qlut)) {
#if FASTOPS_VERIFY
        if (!npu_gemm_impl(W, N, X, M, K, w_off, x_off, bias, mult, shift, out_off,
                           act_min, act_max, out, false))
          return false;
#endif
        obase = d3;
        ors = crs;
        fused_chain = true;
      }
    }
  }
  auto at = [&](int m, int n) {
    return obase + (size_t)(n / oD) * ohs + (size_t)m * ors + n % oD;
  };
  const int32_t kxw = K * w_off * x_off;
  const uint32_t ones = (x_off != 0) ? 1u : 0u;   // need sum_k W[n][k]
  const bool use_wb = NPU_AXI_WB && (fused_chain || (N % 4 == 0)) && (ors % 4 == 0) &&
                      (ohs % 4 == 0) && (fused_chain || (oD % 4 == 0)) &&
                      (((uintptr_t)obase & 3) == 0);
  if (x_ok && (w_off == 0) && (M <= m_step) && w_const) {
    const size_t obytes = fused ? ((size_t)(N / oD - 1) * ohs + (size_t)M * oD)
                                : ((size_t)(M - 1) * ors + N);
    const bool ov = (uintptr_t)obase < (uintptr_t)Xp + (size_t)M * Kp &&
                    (uintptr_t)Xp < (uintptr_t)obase + obytes;
    if (ov) { xc.valid = false; }
    else { xc.ptr = Xp; xc.words = x_words; xc.valid = true; }
  } else {
    xc.valid = false;
  }

  // Precompute output-channel tiles (up to kLanes=24; fused QKV splits at head boundary oD=64)
  // and their output offsets so the hot tile loop avoids div/rem.
  int tile_n0[256], tile_nl[256], tile_off[256];
  int tiles = 0;
  int th = 0, tc = 0;
  for (int n0 = 0; n0 < N;) {
    int nl = (N - n0 < kLanes) ? (N - n0) : kLanes;
    if (fused && tc + nl > oD) nl = oD - tc;
    tile_n0[tiles] = n0;
    tile_nl[tiles] = nl;
    tile_off[tiles] = fused ? (th * ohs + tc) : n0;
    ++tiles;
    n0 += nl;
    if (fused) {
      tc += nl;
      if (tc == oD) { tc = 0; ++th; }
    }
  }

  // requantization runs on the NPU (READ_Q)
  npu(NPU_SET, 0x2000, (uint32_t)mult);
  npu(NPU_SET, 0x2001, (uint32_t)shift);
  npu(NPU_SET, 0x2002, (uint32_t)out_off);
  npu(NPU_SET, 0x2003, (uint32_t)act_min);
  npu(NPU_SET, 0x2004, (uint32_t)act_max);
  npu(NPU_SET, 0x2005, w_off != 0 ? 1u : 0u);
  static const uint8_t* last_qlut = nullptr;
  if (fused_chain) {
    if (last_qlut != qlut) {
      for (int v = 0; v < 256; ++v) npu(NPU_SET, 0xB000u | (uint32_t)v, qlut[v]);
      last_qlut = qlut;
    }
    npu(NPU_SET, 0x2006, 1u);
  } else {
    npu(NPU_SET, 0x2006, 0u);
  }

  // Make DDR up to date for the operands the CPU may have written. One walk
  // covers both and leaves the D-cache empty, so the output needs no further
  // invalidation: nothing below touches the output buffer before the NPU has
  // written it.
  const size_t x_dirty = x_reuse ? 0 : (size_t)M * Kp, w_dirty = w_const ? 0 : (size_t)N * Kp;
  bool walked = false;
#if NPU_WALK_INVAL
  if (use_wb && (x_dirty >= NPU_WALK_INVAL_MIN || w_dirty >= NPU_WALK_INVAL_MIN)) {
    npu_hw::clean_all();
    walked = true;
  }
#endif
  if (!walked) {
    if (x_dirty) clean_range(Xp, x_dirty);
    if (w_dirty) clean_range(Wp, w_dirty);
  }

  for (int m0 = 0; m0 < M; m0 += m_step) {
    const int mc = (M - m0 < m_step) ? M - m0 : m_step;
    if (!x_reuse) {
      npu(NPU_LOAD_X, after_mem_idle(Xp, (uintptr_t)(Xp + (size_t)m0 * Kp)),
          (uintptr_t)(mc * Kw));
    }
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

    // Tiles of up to 24 output channels, double-buffered: tile t uses W bank and
    // C bank (t & 1). LOAD_W and RUN return at once and run in the background;
    // the NPU itself holds back an instruction whose bank is still busy. So
    // while the NPU loads and computes tile t+1, the CPU reads/drains tile t.
    auto load_w = [&](int t) {
      const int n0 = tile_n0[t];
      const int nl = tile_nl[t];
      const uint32_t b = (uint32_t)(t & 1);
      npu(NPU_LOAD_W, (uintptr_t)(Wp + (size_t)n0 * Kp),
          ((uintptr_t)nl << 16) | Kw | (b << 24));
    };
    auto run = [&](int t) {
      const uint32_t b = (uint32_t)(t & 1);
      npu(NPU_RUN, (uintptr_t)mc | (ones << 16) | (b << 18) | (b << 19), Kw);
    };
#if NPU_W_PREFETCH
    // W of tile t+2 is loaded while tile t+1 runs and tile t drains:
    // its bank is free as soon as RUN(t) is done, which is when RUN(t+1) is
    // accepted.
    load_w(0);
    run(0);
    if (tiles > 1) load_w(1);
#else
    load_w(0);
    run(0);
#endif
    if (m0 == 0 && use_wb && !walked) {
      if (NPU_WALK_INVAL && (size_t)M * N >= NPU_WALK_INVAL_MIN) {
        npu_hw::clean_all();
      } else if (!fused && !fused_bmm) {
        npu_hw::inval_for_wb(obase, (size_t)M * ors);
      } else if (fused) {
        for (int h = 0; h < N / oD; ++h)
          npu_hw::inval_for_wb(obase + (size_t)h * ohs, (size_t)M * oD);
      } else if ((((uintptr_t)obase & 31) == 0) && ((ors & 31) == 0) && ((N & 31) == 0)) {
        const size_t n_lines = (size_t)N / 32;
        uint8_t* row_p = reinterpret_cast<uint8_t*>(obase);
        for (int m = 0; m < M; ++m, row_p += ors) {
          for (size_t l = 0; l < n_lines; ++l)
            cbo_invalidate(row_p + l * 32);
        }
      } else {
        for (int m = 0; m < M; ++m)
          npu_hw::inval_for_wb(obase + (size_t)m * ors, (size_t)N);
      }
    }
    if (m0 == 0 && use_wb) (void)npu(NPU_SET, 0xA001, npu_hw::mem_idle_barrier((uintptr_t)ors));
    for (int t = 0; t < tiles; ++t) {
      const int n0 = tile_n0[t];
      const int nl = tile_nl[t];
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
        npu_hw::wb_setup(obase + (size_t)m0 * ors + tile_off[t], (uint32_t)ors, (uint32_t)groups, (uint32_t)mc);
        npu(NPU_READ_Q, (uintptr_t)mc | bank, (uintptr_t)groups);
        npu(NPU_VEC, 2, 0);   // drain QSTART + AXI WB while RUN(t+1) / LOAD_W(t+2) run
        if (skip_op >= 0) take_alive(n0);
        if (cs) {
          cs->direct = true;
          for (int l = 0; l < nl; ++l)
            cs->sum[n0 + l] += (int32_t)npu(NPU_READ_C, 1u << 10, (uintptr_t)l);
        }
        continue;
      }
      npu(NPU_READ_Q, (uintptr_t)mc | bank, (uintptr_t)groups);   // QSTART
      if (cs) {   // G2: N is a multiple of 4 (nl is also a multiple of 4)
        const bool al = ((((uintptr_t)(out + (size_t)m0 * N + n0)) & 3) == 0) && ((N & 3) == 0);
        int8_t* o = out + (size_t)m0 * N + n0;
        if (al && groups == 6) {
          for (int m = 0; m < mc; ++m, o += N) {
            uint32_t* q = reinterpret_cast<uint32_t*>(o);
            q[0] = npu(NPU_VEC, 1, 0);
            q[1] = npu(NPU_VEC, 1, 0);
            q[2] = npu(NPU_VEC, 1, 0);
            q[3] = npu(NPU_VEC, 1, 0);
            q[4] = npu(NPU_VEC, 1, 0);
            q[5] = npu(NPU_VEC, 1, 0);
          }
        } else if (al) {
          for (int m = 0; m < mc; ++m, o += N) {
            uint32_t* q = reinterpret_cast<uint32_t*>(o);
            for (int g = 0; g < groups; ++g) q[g] = npu(NPU_VEC, 1, 0);
          }
        } else {
          for (int m = 0; m < mc; ++m, o += N) {
            for (int g = 0; g < groups; ++g) {
              const uint32_t w = npu(NPU_VEC, 1, 0);
              for (int j = 0; j < 4; ++j) o[4 * g + j] = (int8_t)(w >> (8 * j));
            }
          }
        }
        npu(NPU_VEC, 2, 0);   // STOP
        cs->direct = true;
        for (int l = 0; l < nl; ++l)
          cs->sum[n0 + l] += (int32_t)npu(NPU_READ_C, 1u << 10, (uintptr_t)l);
        continue;
      }
      int8_t* o = obase + (size_t)m0 * ors + tile_off[t];
      const bool al = (((uintptr_t)o & 3) == 0) && ((ors & 3) == 0);
      if (al && nl == 24) {
        for (int m = 0; m < mc; ++m, o += ors) {
          uint32_t* q = reinterpret_cast<uint32_t*>(o);
          q[0] = npu(NPU_VEC, 1, 0);
          q[1] = npu(NPU_VEC, 1, 0);
          q[2] = npu(NPU_VEC, 1, 0);
          q[3] = npu(NPU_VEC, 1, 0);
          q[4] = npu(NPU_VEC, 1, 0);
          q[5] = npu(NPU_VEC, 1, 0);
        }
      } else if (al && ((nl & 3) == 0)) {
        for (int m = 0; m < mc; ++m, o += ors) {
          uint32_t* q = reinterpret_cast<uint32_t*>(o);
          for (int g = 0; g < groups; ++g) q[g] = npu(NPU_VEC, 1, 0);
        }
      } else {
        for (int m = 0; m < mc; ++m, o += ors) {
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
      }
      npu(NPU_VEC, 2, 0);   // STOP
      if (skip_op >= 0) take_alive(n0);
    }
  }
  if (skip_op >= 0) {
    g_alive.buf = out;
    g_alive.op = skip_op;
    g_alive.inf = bertplan::InferenceCount();
    g_alive.rows = M;
    g_alive.n = N;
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
  if (fused_chain) bertplan::BmmChainHead();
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

namespace {
constexpr int kIdent = 64;
alignas(32) int8_t g_ident[kIdent * kIdent];   // identity matrix, filled and written back once
bool g_ident_ready;
alignas(32) constexpr int8_t kZeroW[kLanes * 16] = {};

void set_requant(int32_t mult, int shift, int32_t out_off, int32_t act_min, int32_t act_max) {
  npu(NPU_SET, 0x2000, (uint32_t)mult);
  npu(NPU_SET, 0x2001, (uint32_t)shift);
  npu(NPU_SET, 0x2002, (uint32_t)out_off);
  npu(NPU_SET, 0x2003, (uint32_t)act_min);
  npu(NPU_SET, 0x2004, (uint32_t)act_max);
  npu(NPU_SET, 0x2005, 0u);   // no per-row term
  npu(NPU_SET, 0x2006, 0u);   // no output table
}
}  // namespace

FcSkipStats& fc_skip_stats() {
  static FcSkipStats s = {0, 0, 0, 0};
  return s;
}

bool npu_gemm_skip_s8(const int8_t* W, int N, const int8_t* X, int M, int K,
                      int32_t w_off, int32_t x_off, const int32_t* bias,
                      int32_t mult, int shift, int32_t out_off,
                      int32_t act_min, int32_t act_max, int8_t* out) {
  if (!NPU_FC_SKIP || !NPU_AXI_WB) return false;
  const int8_t* wt = bertplan::TransposedWeights(W, N, K);
  if (!wt || w_off != 0 || x_off != 128 || M < 1 || M > kMaxRows - 1 ||
      g_alive.op != bertplan::CurrentOp() || g_alive.inf != bertplan::InferenceCount() ||
      g_alive.buf != X || g_alive.rows != M || g_alive.n != K ||
      ((((uintptr_t)X) | ((uintptr_t)out)) & 3) != 0)
    return false;
  g_alive.op = -1;
  int kept = 0;
  for (int w = 0; w < K / 32; ++w)
    for (uint32_t b = g_alive.bm[w]; b != 0; b &= b - 1) ++kept;
  FcSkipStats& st = fc_skip_stats();
  st.cols_kept += kept;
  st.cols_all += K;
  // few zero columns: the short bursts would cost more than they save
  if (kept > K - K / 4 || M * 2 * ((kept + 7) / 8) > kXWords) {
    ++st.dense;
    return false;
  }
  ++st.used;
  if (kept == 0) {   // the NPU needs at least one column
    g_alive.bm[0] = 1;
    kept = 1;
  }
  fastops::LazyFlush();
  npu_hw::clean_all();        // X, WT up to date in DDR; the output range leaves the D-cache
  npu_hw::xmem_invalidate();
  for (int w = 0; w < 64; ++w) npu(NPU_SET, 0xC000u | (uint32_t)w, w < K / 32 ? g_alive.bm[w] : 0u);
  npu(NPU_SET, 0xC040u, (uint32_t)(K / 4 - 1));
  set_requant(mult, shift, out_off, act_min, act_max);
  npu(NPU_LOAD_X, after_mem_idle(X, (uintptr_t)X), (uintptr_t)(M * (K / 4)) | (1u << 29));

  // Packed rows are `pairs` word pairs long, so one W bank holds several tiles
  // of 24 output channels: a group. LOAD_W fills a whole group (one burst per
  // kept column); groups alternate between the W banks, tiles between the C banks.
  const int pairs = (kept + 7) / 8;
  const int tiles = (N + kLanes - 1) / kLanes;
  int per = 256 / pairs;
  if (per > 21) per = 21;   // at most 128 beats per column
  auto load_group = [&](int t0) {
    if (t0 >= tiles) return;
    const int n0 = t0 * kLanes;
    const int n1 = (t0 + per) * kLanes < N ? (t0 + per) * kLanes : N;
    npu(NPU_LOAD_W, (uintptr_t)(wt + n0),
        (1u << 31) | ((uint32_t)((t0 / per) & 1) << 24) | ((uint32_t)((n1 - n0) / 4) << 16) | (uint32_t)pairs);
  };
  // The all-ones row gives sum_k W[n][k] over the packed columns. The padding
  // of X is -128 = -x_off, so stale bytes of W there cancel.
  auto run = [&](int t) {
    const uint32_t wb = (uint32_t)((t / per) & 1), cb = (uint32_t)(t & 1);
    npu(NPU_RUN, (uintptr_t)M | (1u << 16) | (wb << 18) | (cb << 19),
        (uint32_t)(2 * pairs) | ((uint32_t)((t % per) * pairs) << 16));
  };
  load_group(0);
  run(0);
  load_group(per);
  for (int t = 0; t < tiles; ++t) {
    if (t + 1 < tiles) {
      run(t + 1);   // waits for RUN(t) to finish
      if ((t + 1) % per == 0) load_group(t + 1 + per);   // the previous group's bank is free now
    }
    const int n0 = t * kLanes;
    const int nl = N - n0 < kLanes ? N - n0 : kLanes;
    const uint32_t bank = (uint32_t)(t & 1) << 9;
    for (int l = 0; l < nl; ++l) {
      const int32_t sw = (int32_t)npu(NPU_READ_C, (uintptr_t)M | bank, (uintptr_t)l);
      npu(NPU_SET, (uint32_t)l, (uint32_t)((bias ? bias[n0 + l] : 0) + x_off * sw));
    }
    npu_hw::wb_setup(out + n0, (uint32_t)N, (uint32_t)(nl >> 2), (uint32_t)M);
    npu(NPU_READ_Q, (uintptr_t)M | bank, (uintptr_t)(nl >> 2));
    npu(NPU_VEC, 2, 0);
  }
  return true;
}

bool npu_transpose_s8(const int8_t* v, int H, int K, int D, int8_t* out, int Kp) {
  constexpr int kMaxTiles = 96;
  const int per = (Kp + kLanes - 1) / kLanes;   // tiles per matrix
  if (!NPU_AXI_WB || D != kIdent || H < 1 || K < 1 || K > Kp || (Kp & 7) != 0 ||
      H * per > kMaxTiles || ((((uintptr_t)v) | ((uintptr_t)out)) & 3) != 0)
    return false;
  if (!g_ident_ready) {
    for (int i = 0; i < kIdent; ++i) g_ident[i * (kIdent + 1)] = 1;
    clean_range(g_ident, sizeof(g_ident));
    g_ident_ready = true;
  }
  npu_hw::sync_for_npu(v, (size_t)H * K * D, out, (size_t)H * D * Kp);
  npu_hw::xmem_invalidate();
  // C[lane][m] = sum_k W[lane][k] * I[m][k] = W[lane][m]: lane = row of v, so
  // each requantized row m lists column m of v.
  constexpr int Kw = kIdent / 4;
  npu(NPU_LOAD_X, after_mem_idle(g_ident, (uintptr_t)g_ident), (uintptr_t)(kIdent * Kw));
  set_requant(0x7fffffff, 0, 0, -128, 127);   // x * (1 - 2^-31), rounded = x
  for (int l = 0; l < kLanes; ++l) npu(NPU_SET, (uint32_t)l, 0u);
  const int8_t* tw[kMaxTiles];
  int8_t* to[kMaxTiles];
  uint8_t tl[kMaxTiles];
  int n = 0;
  for (int h = 0; h < H; ++h)
    for (int k0 = 0; k0 < Kp; k0 += kLanes, ++n) {
      tw[n] = v + ((size_t)h * K + k0) * D;
      to[n] = out + (size_t)h * D * Kp + k0;
      tl[n] = (uint8_t)(Kp - k0 < kLanes ? Kp - k0 : kLanes);
    }
  // same double buffering as npu_gemm_impl
  auto load_w = [&](int t) {
    npu(NPU_LOAD_W, (uintptr_t)tw[t], ((uintptr_t)tl[t] << 16) | Kw | ((uintptr_t)(t & 1) << 24));
  };
  auto run = [&](int t) {
    const uintptr_t b = (uintptr_t)(t & 1);
    npu(NPU_RUN, (uintptr_t)kIdent | (b << 18) | (b << 19), Kw);
  };
  load_w(0);
  run(0);
  if (n > 1) load_w(1);
  for (int t = 0; t < n; ++t) {
    if (t + 1 < n) run(t + 1);
    if (t + 2 < n) load_w(t + 2);
    const uint32_t groups = (uint32_t)tl[t] >> 2;
    npu_hw::wb_setup(to[t], (uint32_t)Kp, groups, (uint32_t)kIdent);
    npu(NPU_READ_Q, (uintptr_t)kIdent | ((uintptr_t)(t & 1) << 9), groups);
    npu(NPU_VEC, 2, 0);
  }
  return true;
}

bool npu_requant_s8(const int32_t* v, int n, int32_t mult, int shift, int32_t out_off,
                    int32_t act_min, int32_t act_max, int8_t* out) {
  if (n <= 0 || (n & 3) != 0 || ((uintptr_t)out & 3) != 0) return false;
  // W = 0 gives C[lane][0] = 0; the values then go in as the per-lane constant.
  npu(NPU_LOAD_W, (uintptr_t)kZeroW, ((uintptr_t)kLanes << 16) | 4u);
  npu(NPU_RUN, 1u, 4u);
  set_requant(mult, shift, out_off, act_min, act_max);
  uint32_t* o = reinterpret_cast<uint32_t*>(out);
  for (int i = 0; i < n; i += kLanes) {
    const int nl = n - i < kLanes ? n - i : kLanes;
    for (int l = 0; l < nl; ++l) npu(NPU_SET, (uint32_t)l, (uint32_t)v[i + l]);
    npu(NPU_READ_Q, 1u, (uintptr_t)(nl >> 2));
    for (int g = 0; g < nl >> 2; ++g) *o++ = npu(NPU_VEC, 1, 0);
    npu(NPU_VEC, 2, 0);
  }
  return true;
}

PvPad& pv_pad() {
  static PvPad p = {nullptr, nullptr, false, 0};
  return p;
}
