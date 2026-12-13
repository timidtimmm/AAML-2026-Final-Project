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

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#ifndef FASTOPS_VERIFY
#define FASTOPS_VERIFY 0
#endif


namespace fastops {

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
// ADD / SUB / SQUARED_DIFFERENCE share one structure: each input is scaled on
// its own (a 256-entry table built with the reference formula), the two are
// combined, then one output requantization.
// ---------------------------------------------------------------------------
enum ScaledKind { kAdd, kSub, kSquaredDiff };

struct ScaledTables {
  int32_t t1[256];
  int32_t t2[256];
  explicit ScaledTables(const tflite::ArithmeticParams& p) {
    for (int v = -128; v < 128; ++v) {
      t1[v + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input1_offset + v) * (1 << p.left_shift), p.input1_multiplier,
          p.input1_shift);
      t2[v + 128] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (p.input2_offset + v) * (1 << p.left_shift), p.input2_multiplier,
          p.input2_shift);
    }
  }
};

inline bool Scaled(ScaledKind kind, const tflite::ArithmeticParams& p,
                   const tflite::RuntimeShape& s1, const int8_t* a,
                   const tflite::RuntimeShape& s2, const int8_t* b,
                   const tflite::RuntimeShape& so, int8_t* out) {
  const ScaledTables t(p);
  const Requant rq(p.output_multiplier, p.output_shift);
  const int32_t off = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  const int32_t* t1 = t.t1 + 128;
  const int32_t* t2 = t.t2 + 128;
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
  const Requant rq(p.output_multiplier, p.output_shift);
  const int32_t o1 = p.input1_offset, o2 = p.input2_offset;
  const int32_t off = p.output_offset;
  const int32_t lo = p.quantized_activation_min, hi = p.quantized_activation_max;
  return Broadcast(s1, a, s2, b, so, out, [=](int8_t x, int8_t y) -> int8_t {
    return Clamp8(rq((x + o1) * (y + o2)) + off, lo, hi);
  });
}

// ---------------------------------------------------------------------------
// TRANSPOSE (1-byte elements): walk the output in order; the innermost output
// dimension is a memcpy when it is also contiguous in the input.
// ---------------------------------------------------------------------------
inline bool Transpose8(const tflite::TransposeParams& params,
                       const tflite::RuntimeShape& in_shape, const int8_t* in,
                       const tflite::RuntimeShape& out_shape, int8_t* out) {
  const int dims = in_shape.DimensionsCount();
  if (dims < 1 || dims > 6 || params.perm_count != dims) return false;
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
      memcpy(out, p, n);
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
  if (num_axis != 1 || num_dims < 1) return false;
  const int ax = axis[0] < 0 ? axis[0] + num_dims : axis[0];
  if (ax != num_dims - 1) return false;
  const int inner = in_dims[num_dims - 1];
  int rows = 1;
  for (int i = 0; i < num_dims - 1; ++i) rows *= in_dims[i];
  for (int r = 0; r < rows; ++r) {
    int32_t s = 0;
    const In* p = in + (size_t)r * inner;
    for (int k = 0; k < inner; ++k) s += p[k];
    out[r] = (Out)(out[r] + (Out)s);
  }
  return true;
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
