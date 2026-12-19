#ifndef PLATFORM_SW_PROJECT_FAST_OPS_H_
#define PLATFORM_SW_PROJECT_FAST_OPS_H_

// Fast int8 element-wise kernels, bit-exact with the TFLM reference kernels.
// Used from the patched TFLM headers in tflm_patches/ (add.h, mul.h, sub.h,
// squared_difference.cc, reduce.h, transpose.h, softmax.h).
//
// Each fastops:: function returns false if it does not handle the case; the
// caller then runs the original reference code.
//
// FASTOPS_VERIFY=1 (host_sim builds): after the fast path, the reference code
// still runs; on return the two outputs are compared and any difference aborts.

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <new>

#include "npu_hw.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#ifndef FASTOPS_VERIFY
#define FASTOPS_VERIFY 0
#endif


namespace bertplan {   // bert_plan.cc
bool OutputFeedsGemv();
int CurrentOp();
int InferenceCount();
int CurrentNode();
}

namespace fastops {

// Bit-exact tflite::GetReciprocal (gemmlowp one_over_one_plus_x_for_x_in_0_1)
// for x > 0, written for a 32-bit CPU: the signs of the Newton-Raphson
// intermediates are known, so most products need no sign-dependent rounding.
// Checked against gemmlowp for every input of one_over_one_plus_x (2^31 values).
inline int32_t RecipSrdhmPos(int32_t a, int32_t b) {   // product >= 0
  return (int32_t)(((int64_t)a * b + (1 << 30)) >> 31);
}
inline int32_t RecipSrdhm(int32_t a, int32_t b) {   // any sign, not both INT32_MIN
  const int64_t ab = (int64_t)a * b;
  if (ab >= 0) return (int32_t)((ab + (1 << 30)) >> 31);
  return (int32_t)(-((-(ab + (1 - (1 << 30)))) >> 31));   // truncating division
}
inline int32_t RecipSatShl(int32_t x, int e) {   // SaturatingRoundingMultiplyByPOT<e>, e > 0
  const int32_t th = (int32_t)((1u << (31 - e)) - 1);
  if (x > th) return INT32_MAX;
  if (x < -th) return INT32_MIN;
  return (int32_t)((uint32_t)x << e);
}
inline int RecipClz(uint32_t x) {
  int n = 0;
  if (!(x & 0xffff0000u)) { n += 16; x <<= 16; }
  if (!(x & 0xff000000u)) { n += 8; x <<= 8; }
  if (!(x & 0xf0000000u)) { n += 4; x <<= 4; }
  if (!(x & 0xc0000000u)) { n += 2; x <<= 2; }
  if (!(x & 0x80000000u)) { n += 1; }
  return n;
}
inline int32_t Reciprocal(int32_t x, int x_integer_digits, int* num_bits_over_unit) {
  const int h = RecipClz((uint32_t)x);
  *num_bits_over_unit = x_integer_digits - h;
  const int32_t a = (int32_t)(((uint32_t)x << h) - (1u << 31));   // in [0, 2^31)
  const int32_t hd = (int32_t)(((int64_t)a + 0x80000000ll) >> 1);  // RoundingHalfSum(a, 1.0)
  int32_t r = 1515870810 + RecipSrdhm(hd, -1010580540);            // 48/17 - 32/17 * hd
  for (int i = 0; i < 3; ++i) {
    const int32_t om = (1 << 29) - RecipSrdhmPos(hd, r);
    r = r + RecipSatShl(RecipSrdhm(r, om), 2);
  }
  return RecipSatShl(r, 1);
}

// ---------------------------------------------------------------------------
// Deferred RESHAPE copy. An int8 RESHAPE (micro/kernels/reshape.cc) only
// records src -> dst; the next op reads src directly (LazyTake), which saves a
// 64 KB copy per RESHAPE. In this model every int8 RESHAPE is followed directly
// by TRANSPOSE or FULLY_CONNECTED, which take it. Any other patched kernel
// calls LazyFlush() first, which does the copy, so the result is the same
// whatever runs next. src is never overwritten in between: nothing runs
// between the RESHAPE and its consumer, and the consumer falls back to the
// real copy if its output overlaps src.
// ---------------------------------------------------------------------------
struct LazyCopy {
  const int8_t* src;
  int8_t* dst;
  size_t n;
  bool pending;
};
inline LazyCopy& Lazy() {
  static LazyCopy l;   // .bss, no constructor needed
  return l;
}
// ---------------------------------------------------------------------------
// Deferred TRANSPOSE: [1, d1, d2, d3] with perm (0, 2, 1, 3), only when
// bert_plan says the very next op is the single-row BATCH_MATMUL (GEMV) that
// reads this output as its RHS. The GEMV reads row k of head h straight from
// src + (k * d2 + h) * d3 instead. Anything else that finds it pending
// (LazyFlush) does the real transpose first, through a scratch copy if the
// output overlaps the source. Nothing runs between the TRANSPOSE and its
// consumer, so src is still intact then.
// ---------------------------------------------------------------------------
struct LazyTr {
  const int8_t* src;
  const int8_t* orig;   // the real source (src is a private copy in host check builds)
  int8_t* dst;
  int d1, d2, d3;
  bool pending;
};
inline LazyTr& LazyT() {
  static LazyTr t;   // .bss
  return t;
}
inline int8_t* LazyScratch() {
  static int8_t s[65536];
  return s;
}
inline void LazyTrFlush() {
  LazyTr& t = LazyT();
  if (!t.pending) return;
  t.pending = false;
  const size_t n = (size_t)t.d1 * t.d2 * t.d3;
  const int8_t* s = t.src;
  const uintptr_t a = (uintptr_t)s, b = (uintptr_t)t.dst;
  if (a < b + n && b < a + n) {
    if (n > 65536) abort();
    memcpy(LazyScratch(), s, n);
    s = LazyScratch();
  }
  for (int h = 0; h < t.d2; ++h)
    for (int k = 0; k < t.d1; ++k)
      memcpy(t.dst + ((size_t)h * t.d1 + k) * t.d3, s + ((size_t)k * t.d2 + h) * t.d3, t.d3);
}

inline void LazyFlush() {
  LazyTrFlush();
  LazyCopy& l = Lazy();
  if (!l.pending) return;
  l.pending = false;
  memmove(l.dst, l.src, l.n);   // a chained source (RESHAPE of a fused TRANSPOSE) may overlap dst
}
// Input `p` (n bytes) of an op that writes [o, o + on): where to read it from.
inline const int8_t* LazyTake(const int8_t* p, size_t n, const void* o, size_t on) {
  LazyCopy& l = Lazy();
  if (!l.pending) return p;
  const uintptr_t s = (uintptr_t)l.src, ob = (uintptr_t)o;
  const bool overlap = ob < s + l.n && s < ob + on;
  if (p == l.dst && n <= l.n && !overlap) {
    l.pending = false;
#if FASTOPS_VERIFY
    // host builds still copied in RESHAPE: src must be unchanged
    if (memcmp(l.src, l.dst, l.n) != 0) {
      fprintf(stderr, "LAZY RESHAPE: source changed before its consumer\n");
      abort();
    }
#endif
    return l.src;
  }
  LazyFlush();
  return p;
}
// The consumer could not use its fast path after LazyTake: make dst real.
inline void LazyMaterialize(const int8_t* taken, const int8_t* p, size_t n) {
  if (taken != p) memcpy(const_cast<int8_t*>(p), taken, n);
}

// ---------------------------------------------------------------------------
// tflite::MultiplyByQuantizedMultiplier (gemmlowp double rounding), exact:
//   SaturatingRoundingDoublingHighMul(a, m): (a*m + nudge) / 2^31 with a
//     sign-dependent nudge and truncation == (a*m + 2^30) >> 31 (floor);
//     saturation only for a == m == INT32_MIN, impossible here (m > 0).
//   RoundingDivideByPOT(h, r): (h >> r) + (rem > (mask >> 1) + (h < 0)).
// ---------------------------------------------------------------------------
struct Requant {
  int32_t mult;
  int left;
  int right;
  int32_t mask;
  Requant(int32_t m, int shift)
      : mult(m),
        left(shift > 0 ? shift : 0),
        right(shift > 0 ? 0 : -shift),
        mask((shift > 0 ? 0 : (int32_t)((1u << -shift) - 1u))) {}
  inline int32_t operator()(int32_t x) const {
    const int32_t a = x * (1 << left);
    const int32_t h = (int32_t)(((int64_t)a * mult + (1LL << 30)) >> 31);
    const int32_t rem = h & mask;
    const int32_t thr = (mask >> 1) + (h < 0 ? 1 : 0);
    return (h >> right) + (rem > thr ? 1 : 0);
  }
};

inline int8_t Clamp8(int32_t v, int32_t lo, int32_t hi) {
  if (v < lo) v = lo;
  if (v > hi) v = hi;
  return (int8_t)v;
}

// ---------------------------------------------------------------------------
// g(s) = clamp(MBQM(s) + off, lo, hi) without a multiply, exactly.
// g is non-decreasing in s and takes at most 256 values. Find the thresholds
// T_o = min{s : g(s) >= o}; if consecutive thresholds are at least 2^k apart,
// a bucket of width 2^k holds at most one threshold, so
//   g(s) = base[b] + (s >= thr[b]),   b = (s - smin) >> k.
// base / thr are filled by evaluating g itself. Any case that cannot be
// guaranteed (a jump of 2+ output steps, too many buckets, possible overflow
// of the left shift) returns false and the caller keeps the plain formula.
// ---------------------------------------------------------------------------
#if FASTOPS_VERIFY
inline long* MonoStats() { static long n[2]; return n; }   // tables built (host stats)
#endif
struct MonoRequant {
  static constexpr int kMaxBuckets = 4096;
  int32_t smin = 0;
  int k = 0;
  int8_t base[kMaxBuckets];
  int32_t thr[kMaxBuckets];

  inline int8_t operator()(int32_t s) const {
    const uint32_t b = (uint32_t)(s - smin) >> k;
    return (int8_t)(base[b] + (s >= thr[b] ? 1 : 0));
  }

  bool Build(const Requant& rq, int32_t off, int32_t lo, int32_t hi,
             int64_t s_lo, int64_t s_hi) {
    if (s_lo > s_hi || s_lo < INT32_MIN || s_hi > INT32_MAX) return false;
    if (rq.left > 0) {   // s << left must not wrap (keeps g monotonic)
      const int64_t lim = (int64_t)1 << (31 - rq.left);
      if (s_lo < -lim || s_hi >= lim) return false;
    }
    auto g = [&](int64_t v) -> int32_t {
      int32_t o = rq((int32_t)v) + off;
      return o < lo ? lo : (o > hi ? hi : o);
    };
    // thresholds, in increasing order
    int64_t T[256];
    int nT = 0;
    int64_t from = s_lo;
    const int32_t g_lo = g(s_lo), g_hi = g(s_hi);
    for (int32_t o = g_lo + 1; o <= g_hi; ++o) {
      int64_t a = from, b = s_hi;   // g(b) >= o
      while (a < b) {
        const int64_t mid = a + ((b - a) >> 1);
        if (g(mid) >= o) b = mid; else a = mid + 1;
      }
      if (nT > 0 && a == T[nT - 1]) return false;   // output jumps by 2+
      T[nT++] = a;
      from = a;
    }
    int64_t gap = s_hi - s_lo + 1;
    for (int i = 1; i < nT; ++i)
      if (T[i] - T[i - 1] < gap) gap = T[i] - T[i - 1];
    int kk = 0;
    while (kk < 30 && ((int64_t)2 << kk) <= gap) ++kk;   // 2^kk <= gap
    const int64_t nb = ((s_hi - s_lo) >> kk) + 1;
    if (nb > kMaxBuckets) return false;
#if FASTOPS_VERIFY
    MonoStats()[0]++;
    MonoStats()[1] += nb;
#endif
    smin = (int32_t)s_lo;
    k = kk;
    int t = 0;
    for (int64_t bk = 0; bk < nb; ++bk) {
      const int64_t start = s_lo + (bk << kk);
      const int64_t end = start + ((int64_t)1 << kk);   // exclusive
      base[bk] = (int8_t)g(start);
      while (t < nT && T[t] <= start) ++t;
      thr[bk] = (t < nT && T[t] < end) ? (int32_t)T[t] : INT32_MAX;
    }
    return true;
  }
};
inline MonoRequant& Mono() {
  static MonoRequant m;   // .bss, no constructor needed
  return m;
}

// ---------------------------------------------------------------------------
// Broadcast walker: output in row-major order, inputs by NdArrayDesc strides
// (stride 0 = broadcast). Inner loop is specialised on the inner strides.
// `f` is copied into a local so its captured values stay in registers (int8
// stores may alias anything, which otherwise forces reloads every element).
// ---------------------------------------------------------------------------
template <typename F>
inline void Walk(const tflite::NdArrayDesc<5>& d1, const int8_t* a,
                 const tflite::NdArrayDesc<5>& d2, const int8_t* b,
                 const tflite::RuntimeShape& eo, int8_t* out, const F& f_in) {
  const F f = f_in;
  const int n4 = eo.Dims(4);
  const int t1 = d1.strides[4], t2 = d2.strides[4];
  for (int i0 = 0; i0 < eo.Dims(0); ++i0)
    for (int i1 = 0; i1 < eo.Dims(1); ++i1)
      for (int i2 = 0; i2 < eo.Dims(2); ++i2)
        for (int i3 = 0; i3 < eo.Dims(3); ++i3) {
          const int8_t* pa = a + i0 * d1.strides[0] + i1 * d1.strides[1] +
                             i2 * d1.strides[2] + i3 * d1.strides[3];
          const int8_t* pb = b + i0 * d2.strides[0] + i1 * d2.strides[1] +
                             i2 * d2.strides[2] + i3 * d2.strides[3];
          if (t1 == 1 && t2 == 1) {
            for (int c = 0; c < n4; ++c) out[c] = f(pa[c], pb[c]);
          } else if (t1 == 1 && t2 == 0) {
            const int8_t vb = pb[0];
            for (int c = 0; c < n4; ++c) out[c] = f(pa[c], vb);
          } else if (t1 == 0 && t2 == 1) {
            const int8_t va = pa[0];
            for (int c = 0; c < n4; ++c) out[c] = f(va, pb[c]);
          } else {
            for (int c = 0; c < n4; ++c) out[c] = f(pa[c * t1], pb[c * t2]);
          }
          out += n4;
        }
}

// Lookup tables for the "one operand has few distinct values" case
// (attention: x*scalar, x+scalar, x+mask[col]): one 256-entry table per
// distinct value of the smaller operand, filled with f itself, so the result
// is identical; each element is then a single table lookup.
struct LutStore {
  int8_t table[256][256];
  int16_t slot[256];   // value + 128 -> table index, -1 = none
};
inline LutStore& Luts() {
  static LutStore s;   // .bss, no constructor needed
  return s;
}

template <typename F>
inline bool Broadcast(const tflite::RuntimeShape& s1, const int8_t* a,
                      const tflite::RuntimeShape& s2, const int8_t* b,
                      const tflite::RuntimeShape& so, int8_t* out, const F& f) {
  constexpr int N = 5;
  if (s1.DimensionsCount() > N || s2.DimensionsCount() > N ||
      so.DimensionsCount() > N)
    return false;
  tflite::NdArrayDesc<N> d1, d2;
  tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &d1, &d2);
  const tflite::RuntimeShape eo = tflite::RuntimeShape::ExtendedShape(N, so);

  const int total = eo.FlatSize();
  const int n1 = s1.FlatSize(), n2 = s2.FlatSize();
  const bool small_is_b = n2 <= n1;
  const int8_t* sm = small_is_b ? b : a;
  const int n_small = small_is_b ? n2 : n1;
  if ((long)n_small * 512 <= (long)total * 8) {   // cheap pre-check before scanning
    LutStore& L = Luts();
    for (int v = 0; v < 256; ++v) L.slot[v] = -1;
    int distinct = 0;
    for (int i = 0; i < n_small && (long)distinct * 512 <= total; ++i)
      if (L.slot[sm[i] + 128] < 0) L.slot[sm[i] + 128] = (int16_t)distinct++;
    if ((long)distinct * 512 <= total) {
      for (int v = 0; v < 256; ++v) {
        const int k = L.slot[v];
        if (k < 0) continue;
        const int8_t vs = (int8_t)(v - 128);
        for (int x = -128; x < 128; ++x)
          L.table[k][x + 128] = small_is_b ? f((int8_t)x, vs) : f(vs, (int8_t)x);
      }
      const int16_t* slot = L.slot + 128;
      int8_t(*tab)[256] = L.table;
      if (small_is_b) {
        Walk(d1, a, d2, b, eo, out, [=](int8_t x, int8_t y) -> int8_t {
          return tab[slot[y]][x + 128];
        });
      } else {
        Walk(d1, a, d2, b, eo, out, [=](int8_t x, int8_t y) -> int8_t {
          return tab[slot[x]][y + 128];
        });
      }
      return true;
    }
  }
  Walk(d1, a, d2, b, eo, out, f);
  return true;
}

// ---------------------------------------------------------------------------
// Element-wise ops on the NPU's VEC unit. Output element e reads
//   a[(e / Ha) % Pa] and b[(e / Hb) % Pb]
// which covers every broadcast in this model (same shape, scalar, attention
// mask [125], per-row [125,1], per-column [512]). The NPU looks the bytes up in
// two 256-entry int32 tables (filled here with the reference formula),
// combines them (+, -, *, (.-.)^2) and requantizes exactly like
// MultiplyByQuantizedMultiplier; the CPU only stores 4 results per instruction.
// ---------------------------------------------------------------------------
// operand index == (e / H) % P, with the operand's elements contiguous?
inline bool VecPattern(const tflite::NdArrayDesc<5>& d,
                       const tflite::RuntimeShape& eo, int* H, int* P) {
  int lo = -1, hi = -1;
  for (int i = 0; i < 5; ++i)
    if (d.strides[i] != 0 && eo.Dims(i) > 1) {
      if (lo < 0) lo = i;
      hi = i;
    }
  if (lo < 0) { *H = 1; *P = 1; return true; }   // scalar
  int expect = 1;
  for (int i = hi; i >= lo; --i) {
    if (eo.Dims(i) == 1) continue;
    if (d.strides[i] != expect) return false;
    expect *= eo.Dims(i);
  }
  int h = 1;
  for (int i = hi + 1; i < 5; ++i) h *= eo.Dims(i);
  *H = h;
  *P = expect;
  return true;
}

struct VecScratch {
  alignas(32) int8_t a[131072];   // X_mem holds 128 KiB of A for VEC
  alignas(32) int8_t b[65536];    // B_mem
};
inline VecScratch& VecBuf() {
  static VecScratch v;   // .bss, no constructor needed
  return v;
}

// The NPU also adds up each row (the last output dimension) of the int8
// results while they are produced. If the very next op is a MEAN over that
// last dimension of this output (LayerNorm: residual ADD -> MEAN, SQDIFF ->
// MEAN), SumLastAxis reads those sums (READ_RSUM) instead of loading the
// output again. Valid for one use, same op chain and inference only.
struct VecRowSums {
  const int8_t* out;
  int n, rlen, op, inf;
  bool valid;
  long captured, used;   // statistics (host prints them)
};
inline VecRowSums& VecRows() {
  static VecRowSums r;   // .bss
  return r;
}

// ---------------------------------------------------------------------------
// LayerNorm chain (bert_plan): the residual ADD before a LayerNorm runs in
// "keep" mode: the NPU writes its int8 results into B_mem (in place of its b
// input) instead of returning them, so x never goes to memory. The
// SQUARED_DIFFERENCE then reads x from B_mem ("use B": only the per-row mean
// is loaded) and returns nothing either; the two MEANs use the row sums
// (VecRowSums). Finally LnTail runs the last five ops of the LayerNorm in one
// VEC pass (kind 4) with x still in B_mem. Host check builds (FASTOPS_VERIFY)
// still write every tensor (from the NPU model) so the reference kernels can
// compare.
// ---------------------------------------------------------------------------
enum { kVecNormal = 0, kVecKeep = 1, kVecUseB = 2 };
struct VecState {
  int mode;                 // set by bert_plan around one op
  bool ran;                 // the last Vec call used `mode`
  const int8_t* kept;       // tensor whose values are in B_mem (keep)
  int kept_n, kept_op, kept_inf;
  bool kept_valid;
  const void* phantom[2];   // tensors never written (keep / use-B outputs, board builds)
  long keeps, useb, tails;  // statistics
};
inline VecState& VecSt() {
  static VecState v;   // .bss
  return v;
}
inline bool IsPhantom(const void* p) {
  const VecState& v = VecSt();
  return p && (p == v.phantom[0] || p == v.phantom[1]);
}
}  // namespace fastops
#if FASTOPS_VERIFY
const int8_t* npu_model_vec_last();   // host_npu.cc
#endif
namespace fastops {

struct LutShadow {
  const int32_t* vt1;
  const int32_t* vt2;
  const int32_t* lnt;
};
inline LutShadow& LutCache() {
  static LutShadow s;   // .bss
  return s;
}
// kind: 0 add, 1 sub, 2 mul, 3 squared difference. t1/t2: 256 entries, [v + 128]
inline bool Vec(int kind, const int32_t* t1, const int32_t* t2, int32_t mult,
                int shift, int32_t off, int32_t lo, int32_t hi,
                const tflite::RuntimeShape& s1, const int8_t* a,
                const tflite::RuntimeShape& s2, const int8_t* b,
                const tflite::RuntimeShape& so, int8_t* out,
                bool cache_tables = false) {
  constexpr int N = 5;
  if (s1.DimensionsCount() > N || s2.DimensionsCount() > N ||
      so.DimensionsCount() > N)
    return false;
  tflite::NdArrayDesc<N> d1, d2;
  tflite::NdArrayDescsForElementwiseBroadcast(s1, s2, &d1, &d2);
  const tflite::RuntimeShape eo = tflite::RuntimeShape::ExtendedShape(N, so);
  const int n = eo.FlatSize();
  if (n < 256) return false;   // small ops: setup would cost more than it saves
  int Ha, Pa, Hb, Pb;
  if (!VecPattern(d1, eo, &Ha, &Pa) || !VecPattern(d2, eo, &Hb, &Pb)) return false;
  VecState& vs = VecSt();
  const int mode = vs.mode;
  if (mode == kVecNormal && kind != 1 && Pb > 65536 && Pa <= 65536) {
    const int8_t* tp = a; a = b; b = tp;
    const int32_t* tt = t1; t1 = t2; t2 = tt;
    int ti = Ha; Ha = Hb; Hb = ti;
    ti = Pa; Pa = Pb; Pb = ti;
  }
  if (Pa > 131072 || Pb > 65536 || Ha > 131071 || Hb > 131071) return false;
  vs.ran = false;
  npu_hw::xmem_invalidate();
  if (mode == kVecUseB) {
    // b must be the tensor kept in B_mem (operands swapped for symmetric kinds)
    if (a == vs.kept && b != vs.kept && kind != 1) {
      const int8_t* tp = a; a = b; b = tp;
      const int32_t* tt = t1; t1 = t2; t2 = tt;
      int ti = Ha; Ha = Hb; Hb = ti;
      ti = Pa; Pa = Pb; Pb = ti;
    }
    if (!vs.kept_valid || b != vs.kept || Hb != 1 || Pb != n || n != vs.kept_n) abort();
  } else if (mode == kVecKeep) {
    if (Hb != 1 || Pb != n || (n & 3) != 0 || n > 65536) return false;
  }
  if (!FASTOPS_VERIFY && (IsPhantom(a) || (mode != kVecUseB && IsPhantom(b)))) abort();

  using namespace npu_hw;
  const int8_t* pa = a;
  const int8_t* pb = b;
  if ((uintptr_t)a & 3) { memcpy(VecBuf().a, a, Pa); pa = VecBuf().a; }
  clean_range(pa, Pa);
  if (mode != kVecUseB) {
    if ((uintptr_t)b & 3) { memcpy(VecBuf().b, b, Pb); pb = VecBuf().b; }
    clean_range(pb, Pb);
    vs.kept_valid = false;   // B_mem is loaded below
  }
  const bool use_wb = NPU_AXI_WB && (mode == kVecNormal) &&
                      (((uintptr_t)out & 3) == 0) && ((n & 3) == 0) && (n > 0);
  const bool out_ov_pa = use_wb && ((uintptr_t)out < (uintptr_t)pa + Pa) &&
                         ((uintptr_t)pa < (uintptr_t)out + n);
  if (use_wb) inval_for_wb(out, (size_t)n);

  op(NPU_SET, 0x2000, (uint32_t)mult);
  op(NPU_SET, 0x2001, (uint32_t)shift);
  op(NPU_SET, 0x2002, (uint32_t)off);
  op(NPU_SET, 0x2003, (uint32_t)lo);
  op(NPU_SET, 0x2004, (uint32_t)hi);
  LutShadow& lc = LutCache();
  const bool load_t1 = !cache_tables || lc.vt1 != t1;
  const bool load_t2 = !cache_tables || lc.vt2 != t2;
  if (load_t1 && load_t2) {
    for (int v = 0; v < 256; ++v) {
      op(NPU_SET, 0x3000u | (uint32_t)v, (uint32_t)t1[v]);
      op(NPU_SET, 0x4000u | (uint32_t)v, (uint32_t)t2[v]);
    }
  } else if (load_t1) {
    for (int v = 0; v < 256; ++v) op(NPU_SET, 0x3000u | (uint32_t)v, (uint32_t)t1[v]);
  } else if (load_t2) {
    for (int v = 0; v < 256; ++v) op(NPU_SET, 0x4000u | (uint32_t)v, (uint32_t)t2[v]);
  }
  lc.vt1 = cache_tables ? t1 : nullptr;
  lc.vt2 = cache_tables ? t2 : nullptr;
  op(NPU_SET, 0x5000, (uint32_t)kind);
  op(NPU_SET, 0x5001, (uint32_t)Ha);
  op(NPU_SET, 0x5002, (uint32_t)Pa);
  op(NPU_SET, 0x5003, (uint32_t)Hb);
  op(NPU_SET, 0x5004, (uint32_t)Pb);
  VecRowSums& rsum = VecRows();
  rsum.valid = false;
  const int rlen = so.DimensionsCount() > 0 ? so.Dims(so.DimensionsCount() - 1) : 0;
  const bool want_rows = NPU_VEC_ROWSUM && rlen >= 8 && rlen <= 65536 && n % rlen == 0 &&
                         n / rlen <= 256 && bertplan::CurrentOp() >= 0;
  op(NPU_SET, 0x5005, want_rows ? (uint32_t)rlen : 0u);
  op(NPU_SET, 0x5006, mode == kVecKeep ? 3u : (mode == kVecUseB ? 1u : 0u));
  op(NPU_SET, 0x5007, (uint32_t)n);
  npu_hw::xmem_invalidate();
  if (mode == kVecUseB) {
    op(NPU_LOAD_X, after_mem_idle(pa, (uintptr_t)pa), (uintptr_t)((Pa + 3) / 4));
  } else {
#if NPU_VEC_STREAM
  // b first (synchronous), then a in the background unless out overlaps pa.
  op(NPU_LOAD_X, use_wb ? mem_idle_barrier((uintptr_t)pb) : after_mem_idle(pb, (uintptr_t)pb),
     (uintptr_t)((Pb + 3) / 4) | 0x80000000u);
  op(NPU_LOAD_X, (uintptr_t)pa, (uintptr_t)((Pa + 3) / 4) | (out_ov_pa ? 0u : 0x40000000u));
#else
  op(NPU_LOAD_X, use_wb ? mem_idle_barrier((uintptr_t)pa) : after_mem_idle(pa, (uintptr_t)pa),
     (uintptr_t)((Pa + 3) / 4));
  op(NPU_LOAD_X, (uintptr_t)pb, (uintptr_t)((Pb + 3) / 4) | 0x80000000u);
#endif
  }
  if (use_wb) wb_setup(out, 0, (uint32_t)(n / 4), 1);
  op(NPU_VEC, 0, 0);

  if (mode != kVecNormal || use_wb) {
    // no-FIFO or AXI WB: the engine/WB writes all n elements; STOP waits for it
    op(NPU_VEC, 2, 0);
  }
  if (mode != kVecNormal) {
#if FASTOPS_VERIFY
    memcpy(out, npu_model_vec_last(), n);   // host check: the tensor gets the values anyway
#else
    vs.phantom[mode == kVecKeep ? 0 : 1] = out;
#endif
    if (mode == kVecKeep) {
      vs.kept = out;
      vs.kept_n = n;
      vs.kept_op = bertplan::CurrentOp();
      vs.kept_inf = bertplan::InferenceCount();
      vs.kept_valid = true;
      ++vs.keeps;
    } else {
      ++vs.useb;
    }
    vs.ran = true;
  } else if (!use_wb) {
  int e = 0;
  if (((uintptr_t)out & 3) == 0) {
    fifo_to_words(reinterpret_cast<uint32_t*>(out), n / 4);
    e = n & ~3;
  } else {
    for (; e + 4 <= n; e += 4) {
      const uint32_t w = op(NPU_VEC, 1, 0);
      out[e] = (int8_t)w;
      out[e + 1] = (int8_t)(w >> 8);
      out[e + 2] = (int8_t)(w >> 16);
      out[e + 3] = (int8_t)(w >> 24);
    }
  }
  if (e < n) {
    const uint32_t w = op(NPU_VEC, 1, 0);
    for (int j = 0; e + j < n; ++j) out[e + j] = (int8_t)(w >> (8 * j));
  }
  op(NPU_VEC, 2, 0);   // STOP: engine idle again before any other NPU instruction
  }
  if (want_rows) {
    rsum.out = out;
    rsum.n = n;
    rsum.rlen = rlen;
    rsum.op = bertplan::CurrentOp();
    rsum.inf = bertplan::InferenceCount();
    rsum.valid = true;
    ++rsum.captured;
  }
  return true;
}

// ---------------------------------------------------------------------------
// ADD / SUB / SQUARED_DIFFERENCE share one structure: each input is scaled on
// its own (a 256-entry table built with the reference formula), the two are
// combined, then one output requantization.
// ---------------------------------------------------------------------------
enum ScaledKind { kAdd, kSub, kSquaredDiff };

struct ScaledTables {
  int32_t t1[256];
  int32_t t2[256];
  int32_t mn1, mx1, mn2, mx2;   // smallest / largest entry of t1, t2
  explicit ScaledTables(const tflite::ArithmeticParams& p) {
    for (int v = -128; v < 128; ++v) {
      t1[v + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input1_offset + v) * (1 << p.left_shift), p.input1_multiplier,
          p.input1_shift);
      t2[v + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input2_offset + v) * (1 << p.left_shift), p.input2_multiplier,
          p.input2_shift);
    }
    mn1 = mx1 = t1[0];
    mn2 = mx2 = t2[0];
    for (int i = 1; i < 256; ++i) {
      if (t1[i] < mn1) mn1 = t1[i];
      if (t1[i] > mx1) mx1 = t1[i];
      if (t2[i] < mn2) mn2 = t2[i];
      if (t2[i] > mx2) mx2 = t2[i];
    }
  }
};

// ---------------------------------------------------------------------------
// Tables built in Prepare (AllocateTensors, not timed). bert_plan's prepare
// hook builds the tables each ADD / SUB / SQUARED_DIFFERENCE / SOFTMAX node
// needs, and the MEAN output thresholds, from the node's own quantization
// parameters; Eval finds them by node index and compares the full key. A
// table is only built during Invoke if that lookup fails (counted in
// TableStats().invoke_builds; the host build aborts on it). Nothing is kept
// from one inference to the next.
// ---------------------------------------------------------------------------
constexpr int kMaxNodes = 1024;
struct TableStatsT {
  long prep_builds, invoke_builds, prep_nodes;
};
inline TableStatsT& TableStats() {
  static TableStatsT s;   // .bss
  return s;
}
inline const void** PreTab() {
  static const void* p[kMaxNodes];   // node index -> its prepared tables
  return p;
}
inline const void* PreTabFor() {
  const int n = bertplan::CurrentNode();
  return (n >= 0 && n < kMaxNodes) ? PreTab()[n] : nullptr;
}
inline void CountInvokeBuild() {
  ++TableStats().invoke_builds;
#if FASTOPS_VERIFY
  fprintf(stderr, "table built during Invoke (node %d)\n", bertplan::CurrentNode());
  abort();
#endif
}

#ifndef NPU_SCALED_CACHE
#define NPU_SCALED_CACHE 1
#endif
struct ScaledKey {
  int32_t o1, m1, s1, o2, m2, s2, ls;
  bool operator==(const ScaledKey& k) const {
    return o1 == k.o1 && m1 == k.m1 && s1 == k.s1 && o2 == k.o2 && m2 == k.m2 && s2 == k.s2 &&
           ls == k.ls;
  }
};
struct ScaledCacheEntry {
  bool valid;
  ScaledKey key;
  ScaledTables t;
};
inline ScaledKey KeyOf(const tflite::ArithmeticParams& p) {
  const ScaledKey k = {p.input1_offset, p.input1_multiplier, p.input1_shift, p.input2_offset,
                       p.input2_multiplier, p.input2_shift, p.left_shift};
  return k;
}
// Prepare: tables for node `node` (entries shared by nodes with equal keys).
inline void PrepareScaled(int node, const tflite::ArithmeticParams& p) {
  constexpr int kPool = 128;
  alignas(8) static uint8_t mem[kPool * sizeof(ScaledCacheEntry)];   // .bss
  static int used;
  if (node < 0 || node >= kMaxNodes) return;
  ScaledCacheEntry* pool = reinterpret_cast<ScaledCacheEntry*>(mem);
  const ScaledKey k = KeyOf(p);
  int i = 0;
  while (i < used && !(pool[i].key == k)) ++i;
  if (i == used) {
    if (used == kPool) return;
    new (&pool[i].t) ScaledTables(p);
    pool[i].key = k;
    pool[i].valid = true;
    ++used;
    ++TableStats().prep_builds;
  }
  PreTab()[node] = &pool[i];
  ++TableStats().prep_nodes;
}
inline const ScaledTables& ScaledTablesFor(const tflite::ArithmeticParams& p);
// Tables of another node (LayerNorm tail: the SUB inside the fused ops).
inline const ScaledTables& ScaledTablesAt(int node, const tflite::ArithmeticParams& p) {
  const ScaledCacheEntry* e =
      (node >= 0 && node < kMaxNodes) ? static_cast<const ScaledCacheEntry*>(PreTab()[node]) : nullptr;
  if (e && e->valid && e->key == KeyOf(p)) return e->t;
  return ScaledTablesFor(p);
}
inline const ScaledTables& ScaledTablesFor(const tflite::ArithmeticParams& p) {
  const ScaledKey k = KeyOf(p);
  if (NPU_SCALED_CACHE) {
    const ScaledCacheEntry* e = static_cast<const ScaledCacheEntry*>(PreTabFor());
    if (e && e->valid && e->key == k) return e->t;
    CountInvokeBuild();
  }
  static ScaledTables* t;
  alignas(8) static uint8_t mem[sizeof(ScaledTables)];
  t = new (mem) ScaledTables(p);
  return *t;
}

// ---------------------------------------------------------------------------
// int8 softmax tables: exp(-d) and its accumulator-format rescale for
// d = row_max - x in [0, 255], with the reference formula (reference/softmax.h).
// They depend only on (input_multiplier, input_left_shift, diff_min).
// ---------------------------------------------------------------------------
struct ExpTables {
  bool valid;
  int32_t mult, shift, diff_min;
  int n_valid;   // only d < n_valid pass diff >= diff_min
  int32_t exp_raw[256];
  int32_t acc_raw[256];
};
inline void BuildExpTables(const tflite::SoftmaxParams& params, ExpTables* tb) {
  using FixedPointScaledDiff = gemmlowp::FixedPoint<int32_t, 5>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;
  tb->n_valid = 0;
  for (int d = 0; d < 256; ++d) {
    const int32_t input_diff = -d;
    if (input_diff < params.diff_min) break;
    const int32_t input_diff_rescaled = tflite::MultiplyByQuantizedMultiplierGreaterThanOne(
        input_diff, params.input_multiplier, params.input_left_shift);
    const FixedPoint0 e =
        gemmlowp::exp_on_negative_values(FixedPointScaledDiff::FromRaw(input_diff_rescaled));
    tb->exp_raw[d] = e.raw();
    tb->acc_raw[d] = gemmlowp::Rescale<12>(e).raw();
    tb->n_valid = d + 1;
  }
  tb->mult = params.input_multiplier;
  tb->shift = params.input_left_shift;
  tb->diff_min = params.diff_min;
  tb->valid = true;
}
inline bool ExpMatches(const ExpTables* t, const tflite::SoftmaxParams& p) {
  return t && t->valid && t->mult == p.input_multiplier && t->shift == p.input_left_shift &&
         t->diff_min == p.diff_min;
}
inline void PrepareSoftmax(int node, const tflite::SoftmaxParams& p) {
  constexpr int kPool = 16;
  alignas(8) static uint8_t mem[kPool * sizeof(ExpTables)];   // .bss
  static int used;
  if (node < 0 || node >= kMaxNodes) return;
  ExpTables* pool = reinterpret_cast<ExpTables*>(mem);
  int i = 0;
  while (i < used && !ExpMatches(&pool[i], p)) ++i;
  if (i == used) {
    if (used == kPool) return;
    BuildExpTables(p, &pool[i]);
    ++used;
    ++TableStats().prep_builds;
  }
  PreTab()[node] = &pool[i];
  ++TableStats().prep_nodes;
}
inline const ExpTables& ExpTablesFor(const tflite::SoftmaxParams& p) {
  const ExpTables* e = static_cast<const ExpTables*>(PreTabFor());
  if (ExpMatches(e, p)) return *e;
  CountInvokeBuild();
  alignas(8) static uint8_t mem[sizeof(ExpTables)];
  ExpTables* t = reinterpret_cast<ExpTables*>(mem);
  BuildExpTables(p, t);
  return *t;
}

inline bool Scaled(ScaledKind kind, const tflite::ArithmeticParams& p,
                   const tflite::RuntimeShape& s1, const int8_t* a,
                   const tflite::RuntimeShape& s2, const int8_t* b,
                   const tflite::RuntimeShape& so, int8_t* out) {
  LazyFlush();
  const ScaledTables& t = ScaledTablesFor(p);
  const Requant rq(p.output_multiplier, p.output_shift);
  const int32_t off = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  if (Vec(kind == kAdd ? 0 : (kind == kSub ? 1 : 3), t.t1, t.t2,
          p.output_multiplier, p.output_shift, off, lo, hi, s1, a, s2, b, so, out, true))
    return true;
  const int32_t* t1 = t.t1 + 128;
  const int32_t* t2 = t.t2 + 128;

  // range of the value that gets requantized
  const int64_t mn1 = t.mn1, mx1 = t.mx1, mn2 = t.mn2, mx2 = t.mx2;
  int64_t s_lo, s_hi;
  if (kind == kAdd) { s_lo = mn1 + mn2; s_hi = mx1 + mx2; }
  else if (kind == kSub) { s_lo = mn1 - mx2; s_hi = mx1 - mn2; }
  else {
    const int64_t dmax = (mx1 - mn2 > mx2 - mn1) ? mx1 - mn2 : mx2 - mn1;
    s_lo = 0; s_hi = dmax * dmax;
  }
  const bool big = so.FlatSize() >= 16384;
  MonoRequant& mq = Mono();
  if (big && kind != kSquaredDiff && mq.Build(rq, off, lo, hi, s_lo, s_hi)) {
    // copy the table description into the lambda (registers, not memory)
    const int32_t smin = mq.smin;
    const int k = mq.k;
    const int8_t* base = mq.base;
    const int32_t* thr = mq.thr;
    if (kind == kAdd)
      return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
        const int32_t v = t1[x] + t2[y];
        const uint32_t i = (uint32_t)(v - smin) >> k;
        return (int8_t)(base[i] + (v >= thr[i] ? 1 : 0));
      });
    return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
      const int32_t v = t1[x] - t2[y];
      const uint32_t i = (uint32_t)(v - smin) >> k;
      return (int8_t)(base[i] + (v >= thr[i] ? 1 : 0));
    });
  }
  switch (kind) {
    case kAdd:
      return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
        return Clamp8(rq(t1[x] + t2[y]) + off, lo, hi);
      });
    case kSub:
      return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
        return Clamp8(rq(t1[x] - t2[y]) + off, lo, hi);
      });
    default:
      return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
        const int32_t d = t1[x] - t2[y];
        return Clamp8(rq(d * d) + off, lo, hi);
      });
  }
}

// MUL: out = clamp(MBQM((x + o1) * (y + o2)) + off)
inline bool Mul(const tflite::ArithmeticParams& p,
                const tflite::RuntimeShape& s1, const int8_t* a,
                const tflite::RuntimeShape& s2, const int8_t* b,
                const tflite::RuntimeShape& so, int8_t* out) {
  LazyFlush();
  const Requant rq(p.output_multiplier, p.output_shift);
  const int32_t o1 = p.input1_offset, o2 = p.input2_offset;
  const int32_t off = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  {
    int32_t m1[256], m2[256];
    for (int v = 0; v < 256; ++v) { m1[v] = v - 128 + o1; m2[v] = v - 128 + o2; }
    if (Vec(2, m1, m2, p.output_multiplier, p.output_shift, off, lo, hi, s1, a, s2,
            b, so, out))
      return true;
  }
  // product range: corners of [-128+o1, 127+o1] x [-128+o2, 127+o2]
  const int64_t a0 = -128 + o1, a1 = 127 + o1, b0 = -128 + o2, b1 = 127 + o2;
  int64_t c[4] = {a0 * b0, a0 * b1, a1 * b0, a1 * b1};
  int64_t s_lo = c[0], s_hi = c[0];
  for (int i = 1; i < 4; ++i) {
    if (c[i] < s_lo) s_lo = c[i];
    if (c[i] > s_hi) s_hi = c[i];
  }
  MonoRequant& mq = Mono();
  if (so.FlatSize() >= 16384 && mq.Build(rq, off, lo, hi, s_lo, s_hi)) {
    const int32_t smin = mq.smin;
    const int k = mq.k;
    const int8_t* base = mq.base;
    const int32_t* thr = mq.thr;
    return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
      const int32_t v = (x + o1) * (y + o2);
      const uint32_t i = (uint32_t)(v - smin) >> k;
      return (int8_t)(base[i] + (v >= thr[i] ? 1 : 0));
    });
  }
  return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
    return Clamp8(rq((x + o1) * (y + o2)) + off, lo, hi);
  });
}

// ---------------------------------------------------------------------------
// LayerNorm tail on the NPU (VEC kind 4), x in B_mem (kept by the residual ADD):
//   g = MUL(rs, gamma), xm = MUL(x, g), mm = MUL(mean, g), bb = SUB(beta, mm),
//   out = ADD(xm, bb)
// each with its own TFLM parameters; rs / mean: one int8 per row, gamma /
// beta: one int8 per column. Bit-exact with running the five ops.
// ---------------------------------------------------------------------------
struct LnTailArgs {
  const tflite::ArithmeticParams *g, *xm, *mm, *sb, *add;
  int sb_node;              // the SUB's node (its prepared tables)
  const int8_t *gamma, *beta, *rs, *mean;
  int rows, C;
  int8_t* out;
};
// What the hardware supports (checked before the chain starts).
inline bool LnTailOk(const LnTailArgs& a) {
  const tflite::ArithmeticParams* m[3] = {a.g, a.xm, a.mm};
  for (int k = 0; k < 3; ++k) {
    if (m[k]->output_shift > 0 || m[k]->output_multiplier <= 0) return false;
    if (m[k]->input1_offset < -256 || m[k]->input1_offset > 255) return false;
    if (m[k]->input2_offset < -256 || m[k]->input2_offset > 255) return false;
  }
  if (a.sb->output_shift > 0) return false;   // SUB: MultiplyByQuantizedMultiplierSmallerThanOneExp
  const int n = a.rows * a.C;
  return a.C >= 4 && a.C <= 512 && (a.C & 3) == 0 && a.rows >= 1 && a.rows <= 256 && n >= 256 &&
         n <= 65536 && ((uintptr_t)a.out & 3) == 0;
}
inline void LnTail(const LnTailArgs& a) {
  using namespace npu_hw;
  VecState& vs = VecSt();
  const int n = a.rows * a.C;
  if (!vs.kept_valid || vs.kept_n != n || !LnTailOk(a)) abort();
  const ScaledTables& ts = ScaledTablesAt(a.sb_node, *a.sb);
  const ScaledTables& to = ScaledTablesFor(*a.add);
  const int8_t* pg = a.gamma;
  if ((uintptr_t)pg & 3) { memcpy(VecBuf().a, pg, a.C); pg = VecBuf().a; }
  clean_range(pg, a.C);
  // output requant (the ADD) and its two input tables
  op(NPU_SET, 0x2000, (uint32_t)a.add->output_multiplier);
  op(NPU_SET, 0x2001, (uint32_t)a.add->output_shift);
  op(NPU_SET, 0x2002, (uint32_t)a.add->output_offset);
  op(NPU_SET, 0x2003, (uint32_t)a.add->quantized_activation_min);
  op(NPU_SET, 0x2004, (uint32_t)a.add->quantized_activation_max);
  LutShadow& lc = LutCache();
  const bool load_t1 = (lc.vt1 != to.t1);
  const bool load_t2 = (lc.vt2 != to.t2);
  const bool load_lt = (lc.lnt != ts.t2);
  if (load_t1 || load_t2 || load_lt) {
    for (int v = 0; v < 256; ++v) {
      if (load_t1) op(NPU_SET, 0x3000u | (uint32_t)v, (uint32_t)to.t1[v]);
      if (load_t2) op(NPU_SET, 0x4000u | (uint32_t)v, (uint32_t)to.t2[v]);
      if (load_lt) op(NPU_SET, 0x7000u | (uint32_t)v, (uint32_t)ts.t2[v]);   // SUB: mm's table
    }
    lc.vt1 = to.t1;
    lc.vt2 = to.t2;
    lc.lnt = ts.t2;
  }
  // the three MULs: mult, shift, off, min, max, offset of input 1, of input 2
  const tflite::ArithmeticParams* m[3] = {a.g, a.xm, a.mm};
  for (uint32_t k = 0; k < 3; ++k) {
    op(NPU_SET, 0x6000u | (8 * k + 0), (uint32_t)m[k]->output_multiplier);
    op(NPU_SET, 0x6000u | (8 * k + 1), (uint32_t)m[k]->output_shift);
    op(NPU_SET, 0x6000u | (8 * k + 2), (uint32_t)m[k]->output_offset);
    op(NPU_SET, 0x6000u | (8 * k + 3), (uint32_t)m[k]->quantized_activation_min);
    op(NPU_SET, 0x6000u | (8 * k + 4), (uint32_t)m[k]->quantized_activation_max);
    op(NPU_SET, 0x6000u | (8 * k + 5), (uint32_t)m[k]->input1_offset);
    op(NPU_SET, 0x6000u | (8 * k + 6), (uint32_t)m[k]->input2_offset);
  }
  op(NPU_SET, 0x6018, (uint32_t)a.sb->output_multiplier);
  op(NPU_SET, 0x6019, (uint32_t)a.sb->output_shift);
  op(NPU_SET, 0x601a, (uint32_t)a.sb->output_offset);
  op(NPU_SET, 0x601b, (uint32_t)a.sb->quantized_activation_min);
  op(NPU_SET, 0x601c, (uint32_t)a.sb->quantized_activation_max);
  for (int c = 0; c < a.C; ++c)   // SUB: beta's scaled value per column
    op(NPU_SET, 0x8000u | (uint32_t)c, (uint32_t)ts.t1[a.beta[c] + 128]);
  for (int r = 0; r < a.rows; ++r)
    op(NPU_SET, 0x9000u | (uint32_t)r, ((uint32_t)(uint8_t)a.rs[r] << 8) | (uint8_t)a.mean[r]);
  const bool use_wb = NPU_AXI_WB && (((uintptr_t)a.out & 3) == 0) && ((n & 3) == 0);
  if (use_wb) inval_for_wb(a.out, (size_t)n);
  npu_hw::xmem_invalidate();
  op(NPU_SET, 0x5000, 4);
  op(NPU_SET, 0x5001, 1);
  op(NPU_SET, 0x5002, (uint32_t)a.C);
  op(NPU_SET, 0x5003, 1);
  op(NPU_SET, 0x5004, (uint32_t)n);
  op(NPU_SET, 0x5005, 0);
  op(NPU_SET, 0x5006, 0);
  op(NPU_SET, 0x5007, (uint32_t)n);
  op(NPU_LOAD_X, use_wb ? mem_idle_barrier((uintptr_t)pg) : after_mem_idle(pg, (uintptr_t)pg),
     (uintptr_t)(a.C / 4));
  if (use_wb) wb_setup(a.out, 0, (uint32_t)(n / 4), 1);
  op(NPU_VEC, 0, 0);
  if (!use_wb) fifo_to_words(reinterpret_cast<uint32_t*>(a.out), n / 4);
  op(NPU_VEC, 2, 0);
  VecRows().valid = false;
  vs.kept_valid = false;
  vs.phantom[0] = vs.phantom[1] = nullptr;
  ++vs.tails;
}

// ---------------------------------------------------------------------------
// TRANSPOSE (1-byte elements): walk the output in order; the innermost output
// dimension is a memcpy when it is also contiguous in the input.
// ---------------------------------------------------------------------------
inline bool Transpose8(const tflite::TransposeParams& params,
                       const tflite::RuntimeShape& in_shape, const int8_t* in,
                       const tflite::RuntimeShape& out_shape, int8_t* out) {
  const int dims = in_shape.DimensionsCount();
  if (dims < 1 || dims > 6 || params.perm_count != dims) { LazyFlush(); return false; }
  if (dims == 4 && params.perm[0] == 0 && params.perm[1] == 2 && params.perm[2] == 1 &&
      params.perm[3] == 3 && in_shape.Dims(0) == 1 && bertplan::OutputFeedsGemv()) {
    LazyTrFlush();
    const size_t n = (size_t)in_shape.FlatSize();
    const int8_t* s = in;
    LazyCopy& l = Lazy();
    if (l.pending) {
      if (in == l.dst && n <= l.n) { s = l.src; l.pending = false; }
      else LazyFlush();
    }
    LazyTr& t = LazyT();
    t.orig = s;
#if FASTOPS_VERIFY
    // host check builds: keep a private copy as the source and also write the
    // real output, so the reference kernels (and the BMM check) can compare
    static int8_t keep[65536];
    if (n > sizeof(keep)) abort();
    memcpy(keep, s, n);
    s = keep;
#endif
    t.src = s;
    t.dst = out;
    t.d1 = in_shape.Dims(1);
    t.d2 = in_shape.Dims(2);
    t.d3 = in_shape.Dims(3);
    t.pending = true;
#if FASTOPS_VERIFY
    for (int h = 0; h < t.d2; ++h)
      for (int k = 0; k < t.d1; ++k)
        memcpy(out + ((size_t)h * t.d1 + k) * t.d3, s + ((size_t)k * t.d2 + h) * t.d3, t.d3);
#endif
    return true;
  }
  in = LazyTake(in, (size_t)in_shape.FlatSize(), out, (size_t)out_shape.FlatSize());
  int in_stride[6], st[6], ext[6], idx[6];
  in_stride[dims - 1] = 1;
  for (int i = dims - 2; i >= 0; --i)
    in_stride[i] = in_stride[i + 1] * in_shape.Dims(i + 1);
  for (int j = 0; j < dims; ++j) {
    st[j] = in_stride[params.perm[j]];   // input step for output dim j
    ext[j] = out_shape.Dims(j);
    idx[j] = 0;
  }
  const int n = ext[dims - 1];
  const int s = st[dims - 1];
  int rows = 1;
  for (int j = 0; j < dims - 1; ++j) rows *= ext[j];
  int base = 0;
  for (int r = 0; r < rows; ++r) {
    const int8_t* p = in + base;
    if (s == 1) {
      npu_hw::zero_lines(out, (size_t)n);
      if (((uintptr_t)out & 3) == 0 && ((uintptr_t)p & 3) == 0 && (n & 3) == 0 && n <= 256) {
        // short aligned rows (64 bytes here): a word loop beats the call
        uint32_t* o = reinterpret_cast<uint32_t*>(out);
        const uint32_t* q = reinterpret_cast<const uint32_t*>(p);
        for (int k = 0; k < n / 4; ++k) o[k] = q[k];
      } else {
        memcpy(out, p, n);
      }
    } else {
      for (int c = 0; c < n; ++c) out[c] = p[c * s];
    }
    out += n;
    // odometer over the outer output dims
    for (int j = dims - 2; j >= 0; --j) {
      base += st[j];
      if (++idx[j] < ext[j]) break;
      base -= st[j] * ext[j];
      idx[j] = 0;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Sum over the last axis only (MEAN over the hidden dimension): contiguous
// row sums. Integer addition, so the order does not matter.
// ---------------------------------------------------------------------------
template <typename In, typename Out>
inline bool SumLastAxis(const In* in, const int* in_dims, int num_dims,
                        const int* axis, int num_axis, Out* out) {
  LazyFlush();
  if (num_axis != 1 || num_dims < 1) return false;
  const int ax = axis[0] < 0 ? axis[0] + num_dims : axis[0];
  if (ax != num_dims - 1) return false;
  const int inner = in_dims[num_dims - 1];
  int rows = 1;
  for (int i = 0; i < num_dims - 1; ++i) rows *= in_dims[i];
  // the previous op's VEC already summed these rows (see VecRowSums)
  VecRowSums& rs = VecRows();
  if (NPU_VEC_ROWSUM && rs.valid && sizeof(In) == 1 && (In)-1 < 0 &&
      (const void*)in == (const void*)rs.out && inner == rs.rlen && rows * inner == rs.n &&
      bertplan::CurrentOp() == rs.op + 1 && bertplan::InferenceCount() == rs.inf) {
    rs.valid = false;
    ++rs.used;
    for (int r = 0; r < rows; ++r)
      out[r] = (Out)(out[r] + (Out)(int32_t)npu_hw::op(NPU_VEC, 3, (uintptr_t)r));
    return true;
  }
  if (!FASTOPS_VERIFY && IsPhantom(in)) abort();   // never written (LayerNorm chain)
  // int8 rows on the NPU: RUN with W = all ones gives C[.][m] = sum_k X[m][k]
  // (exact integer sums, any order). Rows of whole word pairs, up to 255 per RUN.
  if (NPU_HW_MEAN && sizeof(In) == 1 && (In)-1 < 0 && sizeof(Out) == 4 && (inner & 7) == 0 &&
      inner <= 2048 && rows * inner >= 4096 && ((uintptr_t)in & 3) == 0) {
    using namespace npu_hw;
    const int kw = inner / 4;
    int step = 32768 / kw;   // X_mem words
    if (step > 255) step = 255;
    clean_range(in, (size_t)rows * inner);
    npu_hw::xmem_invalidate();
    for (int r0 = 0; r0 < rows; r0 += step) {
      const int rc = rows - r0 < step ? rows - r0 : step;
      const In* p = in + (size_t)r0 * inner;
      op(NPU_LOAD_X, after_mem_idle(p, (uintptr_t)p), (uintptr_t)(rc * kw));
      op(NPU_RUN, (uintptr_t)rc | (1u << 17), (uintptr_t)kw);
      for (int r = 0; r < rc; ++r)
        out[r0 + r] = (Out)(out[r0 + r] + (Out)(int32_t)op(NPU_READ_C, (uintptr_t)r, 0));
    }
    return true;
  }
  for (int r = 0; r < rows; ++r) {
    int32_t s = 0;
    const In* p = in + (size_t)r * inner;
    for (int k = 0; k < inner; ++k) s += p[k];
    out[r] = (Out)(out[r] + (Out)s);
  }
  return true;
}

// ---------------------------------------------------------------------------
// MEAN (int8 output, reference/reduce.h): the output is a monotone function of
// the row sum (int -> float, * 1/n or / n, * scale, + bias, round, + zero
// point, clamp: each step is monotone). In Prepare, MeanPrepare finds for
// every reachable output q the smallest sum giving q (binary search over the
// exact float formula MeanOut), per parameter set (scale, bias, output zero
// point, element count). Eval then finds q with a binary search over these
// thresholds: the same value as the float formula, for any sum.
// ---------------------------------------------------------------------------
inline int MeanOut(int32_t sum, float scale, float bias, int32_t zp, int32_t n) {
  // exactly the float steps of reference/reduce.h (QuantizedMeanOrSum, mean)
  const float n_f = static_cast<float>(n);
  const bool pow2 = (n & (n - 1)) == 0;
  const float inv_n = 1.0f / n_f;
  const float s = static_cast<float>(sum);
  const float float_mean = pow2 ? s * inv_n : s / n_f;
  float result = tflite::TfLiteRound(float_mean * scale + bias) + zp;
  if (result > 127.0f) result = 127.0f;
  if (result < -128.0f) result = -128.0f;
  return static_cast<int>(static_cast<int8_t>(result));
}
struct MeanTable {
  uint32_t scale_bits, bias_bits;
  int32_t zp, n;
  int nq;              // reachable outputs
  int32_t lo[256];     // smallest sum giving out[k], increasing
  int8_t out[256];
  // Buckets of 2^bshift sums starting at base = lo[1] (the first step) and
  // covering up to lo[nq - 1]: bk[b] is the largest k with lo[k] <= the
  // first sum of bucket b. Lookup steps forward from there.
  static constexpr int kBuckets = 1024;
  int bshift;
  int32_t base;
  uint32_t span;       // sums base .. base + span are covered
  uint8_t bk[kBuckets];
  int Search(int32_t s) const {   // largest k with lo[k] <= s
    int a = 0, b = nq - 1;
    while (a < b) {
      const int m = (a + b + 1) >> 1;
      if (lo[m] <= s) a = m; else b = m - 1;
    }
    return out[a];
  }
  void BuildBuckets() {
    base = nq > 1 ? lo[1] : lo[0];
    span = (uint32_t)(lo[nq - 1] - base);
    bshift = 0;
    while ((span >> bshift) >= (uint32_t)kBuckets) ++bshift;
    int k = 0;
    for (int b = 0; b < kBuckets; ++b) {
      const int64_t first = (int64_t)base + ((int64_t)b << bshift);
      while (k + 1 < nq && lo[k + 1] <= first) ++k;
      bk[b] = (uint8_t)k;
    }
  }
  int Lookup(int32_t s) const {
    if (s < base) return out[0];
    const uint32_t d = (uint32_t)(s - base);
    if (d > span) return out[nq - 1];
    int k = bk[d >> bshift];
    while (k + 1 < nq && lo[k + 1] <= s) ++k;
    return out[k];
  }
};
inline int& MeanTablesUsed() {
  static int u;
  return u;
}
inline MeanTable* MeanPool() {
  static MeanTable t[48];   // .bss
  return t;
}
inline const MeanTable* FindMean(float scale, float bias, int32_t zp, int32_t n) {
  uint32_t sb, bb;
  memcpy(&sb, &scale, 4);
  memcpy(&bb, &bias, 4);
  MeanTable* t = MeanPool();
  for (int k = 0; k < MeanTablesUsed(); ++k)
    if (t[k].scale_bits == sb && t[k].bias_bits == bb && t[k].zp == zp && t[k].n == n)
      return &t[k];
  return nullptr;
}
// Prepare: thresholds for sums of n int8 values.
inline void MeanPrepare(float scale, float bias, int32_t zp, int32_t n) {
  if (n <= 0 || n > 65536 || FindMean(scale, bias, zp, n)) return;
  if (MeanTablesUsed() == 48) return;
  MeanTable& e = MeanPool()[MeanTablesUsed()];
  memcpy(&e.scale_bits, &scale, 4);
  memcpy(&e.bias_bits, &bias, 4);
  e.zp = zp;
  e.n = n;
  const int32_t smin = -128 * n, smax = 127 * n;
  int32_t from = smin;
  int q = MeanOut(smin, scale, bias, zp, n);
  e.nq = 0;
  e.lo[e.nq] = smin;
  e.out[e.nq++] = (int8_t)q;
  const int qmax = MeanOut(smax, scale, bias, zp, n);
  while (q < qmax) {
    // smallest s > from with MeanOut(s) > q (MeanOut is non-decreasing):
    // start from the real-valued crossing point, then step with the exact
    // formula, so the estimate only affects how many steps it takes
    double est = ((double)q + 0.5 - zp - bias) / scale * n;
    int32_t a = (est < (double)from + 1) ? from + 1 : (est > (double)smax ? smax : (int32_t)est);
    if (MeanOut(a, scale, bias, zp, n) > q) {
      while (a - 1 > from && MeanOut(a - 1, scale, bias, zp, n) > q) --a;
    } else {
      while (a < smax && MeanOut(a, scale, bias, zp, n) <= q) ++a;
    }
    q = MeanOut(a, scale, bias, zp, n);
    e.lo[e.nq] = a;
    e.out[e.nq++] = (int8_t)q;
    from = a;
  }
  e.BuildBuckets();
#if FASTOPS_VERIFY
  // host check: every possible sum gives the float formula's value
  for (int32_t v = smin; v <= smax; ++v)
    if (e.Lookup(v) != MeanOut(v, scale, bias, zp, n) || e.Search(v) != e.Lookup(v)) {
      fprintf(stderr, "MEAN thresholds wrong at sum %d\n", (int)v);
      abort();
    }
#endif
  ++MeanTablesUsed();
  ++TableStats().prep_builds;
}

// ---------------------------------------------------------------------------
// Verification (host only)
// ---------------------------------------------------------------------------
#if FASTOPS_VERIFY
inline long& VerifiedCalls() {
  static long n = 0;
  return n;
}
struct VerifyGuard {
  const char* name;
  const void* out;
  size_t bytes;
  void* copy = nullptr;
  VerifyGuard(const char* n, const void* o, size_t b) : name(n), out(o), bytes(b) {}
  // fast result is in `out`: keep a copy; the reference then overwrites `out`
  void arm() {
    ++VerifiedCalls();
    copy = malloc(bytes);
    memcpy(copy, out, bytes);
  }
  ~VerifyGuard() {
    if (!copy) return;
    if (memcmp(copy, out, bytes) != 0) {
      const uint8_t* f = (const uint8_t*)copy;
      const uint8_t* r = (const uint8_t*)out;
      size_t i = 0;
      while (f[i] == r[i]) ++i;
      fprintf(stderr, "FASTOPS MISMATCH in %s at byte %zu: fast=%d ref=%d\n", name,
              i, (int8_t)f[i], (int8_t)r[i]);
      abort();
    }
    free(copy);
  }
};
#define FASTOPS_TRY(name, out, bytes, call)            \
  fastops::VerifyGuard fastops_guard_(name, out, bytes); \
  if (call) fastops_guard_.arm()
#else
#define FASTOPS_TRY(name, out, bytes, call) \
  if (call) return
#endif

}  // namespace fastops

#endif  // PLATFORM_SW_PROJECT_FAST_OPS_H_
