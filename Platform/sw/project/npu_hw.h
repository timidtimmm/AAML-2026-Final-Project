#ifndef PLATFORM_SW_PROJECT_NPU_HW_H_
#define PLATFORM_SW_PROJECT_NPU_HW_H_

// NPU instruction helpers shared by npu_gemm.cc (GEMM) and fast_ops.h (VEC).
// See Platform/hw/srcs/NPU.v for the instruction set.

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"

#define NPU_LOAD_X 1   // rs1 = addr, rs2 = words (rs2[31] = 1: into B_mem; rs2[29] = 1: keep only the columns of the bitmap)
#define NPU_LOAD_W 2   // rs1 = addr, rs2 = (bank << 24) | (lanes << 16) | Kw   (async; rs2[31] = 1: gather, see FcSkip in npu_gemm.cc)
#define NPU_RUN    3   // rs1 = M | (ones << 16) | (onesw << 17) | (w bank << 18) | (c bank << 19), rs2 = Kw | (first word pair of W << 16)   (async)
#define NPU_READ_C 4   // rs1 = m | (c bank << 9), rs2 = lane
#define NPU_READ_Q 5   // QSTART: rs1 = rows | (c bank << 9), rs2 = groups; results via NPU_VEC read
#define NPU_SET    6   // rs1 = selector, rs2 = value
#define NPU_VEC    7   // rs1 = 0 start, 1 next 4 element-wise results, 2 stop, 3 row sum rs2 (READ_RSUM)
#define NPU_SMX    0   // int8 softmax: rs1[31:28] = sub-op (see NPU.v)

// SMX sub-ops (rs1[31:28])
#define NPU_SMX_START_A 0x10000000u   // | L,  rs2 = rows
#define NPU_SMX_READSUM 0x20000000u   // rs2 = row
#define NPU_SMX_SETROW  0x30000000u   // | exponent << 16 | row,  rs2 = scale
#define NPU_SMX_START_B 0x40000000u
#define NPU_SMX_SETTAB  0x50000000u   // | 0x100 (accT) | d,  rs2 = value

// Feature switches (all 1 = fastest). Turning one off falls back to the
// previous, simpler path; useful when bringing up a new bitstream.
#ifndef NPU_LAZY_RESHAPE    // int8 RESHAPE copy deferred to the next op
#define NPU_LAZY_RESHAPE 1
#endif
#ifndef NPU_HW_MEAN         // MEAN row sums on the NPU
#define NPU_HW_MEAN 1
#endif
#ifndef NPU_VEC_STREAM      // VEC starts while a is still loading (needs the bitstream with async LOAD_X)
#define NPU_VEC_STREAM 1
#endif
#ifndef NPU_VEC_ROWSUM      // VEC also sums each output row; the next op's MEAN uses it (needs READ_RSUM)
#define NPU_VEC_ROWSUM 1
#endif
#ifndef NPU_AXI_WB          // NPU writes GEMM/VEC/LN/SMX outputs directly to DDR via AXI4 bursts
#define NPU_AXI_WB 1
#endif
#ifndef NPU_FC_SKIP         // FC after a ReLU: skip input columns that hold only the zero point
#define NPU_FC_SKIP 1
#endif
#ifndef NPU_WALK_INVAL      // fence.i also empties the D-cache (needs the bitstream whose CL_SCAN invalidates)
#define NPU_WALK_INVAL 1
#endif

namespace npu_hw {

constexpr uintptr_t kLine = 32;  // D-cache line

inline uint32_t op(uint32_t f3, uintptr_t a, uintptr_t b) {
  switch (f3) {  // funct3 has to be a compile-time constant in the instruction
    case NPU_LOAD_X: return cfu_raw_op(NPU_LOAD_X, 0, a, b);
    case NPU_LOAD_W: return cfu_raw_op(NPU_LOAD_W, 0, a, b);
    case NPU_RUN:    return cfu_raw_op(NPU_RUN, 0, a, b);
    case NPU_READ_Q: return cfu_raw_op(NPU_READ_Q, 0, a, b);
    case NPU_SET:    return cfu_raw_op(NPU_SET, 1, a, b);
    case NPU_VEC:    return (__builtin_constant_p(a) && a == 1)
                                ? cfu_raw_op(NPU_VEC, 1, 1, 0)
                                : cfu_raw_op(NPU_VEC, 0, a, b);
    case NPU_SMX:    return cfu_raw_op(NPU_SMX, 0, a, b);
    default:         return cfu_raw_op(NPU_READ_C, 0, a, b);
  }
}

// cbo.zero (Zicboz): the D-cache line holding `p` becomes all zero and dirty,
// without reading it from memory first. Used right before the CPU overwrites a
// whole output line, so the store does not have to fetch the old line from DDR
// (write-allocate). Turn off with NPU_CBO_ZERO=0 (e.g. on an older bitstream).
#ifndef NPU_CBO_ZERO
#define NPU_CBO_ZERO 1
#endif
inline void cbo_zero_line(void* p) {
#if defined(__riscv) && NPU_CBO_ZERO
  register uintptr_t a0 asm("a0") = (uintptr_t)p;
  __asm__ volatile(".balign 4\n\t.word 0x0045200F" : "+r"(a0) : : "memory");
#else
  (void)p;
#endif
}
// Zero every line that lies entirely inside [p, p + n) (the caller then
// writes all of [p, p + n), so nothing else in those lines is lost).
inline void zero_lines(void* p, size_t n) {
#if defined(__riscv) && NPU_CBO_ZERO
  uintptr_t a = ((uintptr_t)p + kLine - 1) & ~(kLine - 1);
  const uintptr_t e = (uintptr_t)p + n;
  for (; a + kLine <= e; a += kLine) cbo_zero_line((void*)a);
#else
  (void)p;
  (void)n;
#endif
}
// Store n_words results from the FIFO (VEC READ) to the word-aligned out,
// zeroing each whole line first.
inline void fifo_to_words(uint32_t* o, int n_words) {
  uint32_t* const end = o + n_words;
#if NPU_CBO_ZERO
  while (o < end && (((uintptr_t)o & (kLine - 1)) != 0)) {
    *o++ = op(NPU_VEC, 1, 0);
  }
  while (o + 8 <= end) {
    cbo_zero_line(o);
    for (int k = 0; k < 8; ++k) o[k] = op(NPU_VEC, 1, 0);
    o += 8;
  }
#endif
  while (o < end) {
    *o++ = op(NPU_VEC, 1, 0);
  }
}

// The NPU reads DDR directly: write back anything the CPU still has dirty in the D-cache.
// fence.i makes the D-cache write back every dirty line (64 sets scanned in
// hardware, writes posted, then it waits for all of them), so DDR is up to date
// for any range. From 4 KiB (128 lines) up that beats one cbo.clean per line
// (measured in the RTL co-sim: 2 K / 4 K / 8 K / 16 K / 32 K thresholds).
// The same walk also invalidates every line (see inval_for_wb).
#ifndef NPU_CLEAN_ALL_MIN
#define NPU_CLEAN_ALL_MIN 4096
#endif
inline void clean_all() {
#if defined(__riscv)
  __asm__ volatile(".word 0x0000100F" ::: "memory");   // fence.i
#endif
}
inline void clean_range(const void* p, size_t bytes) {
  if (NPU_CLEAN_ALL_MIN > 0 && bytes >= NPU_CLEAN_ALL_MIN) {
    clean_all();
    return;
  }
  uintptr_t a = (uintptr_t)p & ~(kLine - 1);
  const uintptr_t end = (uintptr_t)p + bytes;
  for (; a < end; a += kLine) cbo_clean((const void*)a);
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

inline void cbo_flush_line(const volatile void* addr) {
#if defined(__riscv)
  register uintptr_t a0 asm("a0") = (uintptr_t)addr;
  __asm__ volatile(".balign 4\n\t.word 0x0025200F"
                   : "+r"(a0)
                   :
                   : "memory");
#else
  (void)addr;
#endif
}

// Prepare [p, p + bytes) for direct NPU AXI writeback: flush partial boundary
// cache lines so unrelated neighbors are preserved, and invalidate fully covered
// interior lines without writing back stale data.
// From NPU_WALK_INVAL_MIN bytes up, one fence.i walk (write back everything,
// then empty the 4 KB D-cache) replaces the per-line loop: same guarantee for
// this range, and one walk of 64 sets instead of bytes / 32 CBOs.
#ifndef NPU_WALK_INVAL_MIN
#define NPU_WALK_INVAL_MIN 1024
#endif
inline void inval_for_wb(void* p, size_t bytes) {
  if (bytes == 0) return;
#if defined(__riscv) && NPU_WALK_INVAL
  if (bytes >= NPU_WALK_INVAL_MIN) {
    clean_all();
    return;
  }
#endif
  const uintptr_t start = reinterpret_cast<uintptr_t>(p);
  const uintptr_t end = start + bytes;
  const uintptr_t first = start & ~(kLine - 1);
  const uintptr_t last = (end - 1) & ~(kLine - 1);
  if (first == last) {
    if (start == first && bytes == kLine) {
      cbo_invalidate(reinterpret_cast<const volatile void*>(first));
    } else {
      cbo_flush_line(reinterpret_cast<const volatile void*>(first));
    }
    return;
  }
  uintptr_t a = first;
  if (start != first) {
    cbo_flush_line(reinterpret_cast<const volatile void*>(a));
    a += kLine;
  }
  const bool tail_partial = (end & (kLine - 1)) != 0;
  const uintptr_t end_inval = tail_partial ? last : (last + kLine);
  for (; a + 4 * kLine <= end_inval; a += 4 * kLine) {
    cbo_invalidate(reinterpret_cast<const volatile void*>(a));
    cbo_invalidate(reinterpret_cast<const volatile void*>(a + kLine));
    cbo_invalidate(reinterpret_cast<const volatile void*>(a + 2 * kLine));
    cbo_invalidate(reinterpret_cast<const volatile void*>(a + 3 * kLine));
  }
  for (; a < end_inval; a += kLine) {
    cbo_invalidate(reinterpret_cast<const volatile void*>(a));
  }
  if (tail_partial) {
    cbo_flush_line(reinterpret_cast<const volatile void*>(last));
  }
}

// Before one NPU command sequence that reads [in, in + in_bytes) and writes
// [out, out + out_bytes): a single walk covers both when they are large.
inline void sync_for_npu(const void* in, size_t in_bytes, void* out, size_t out_bytes) {
#if defined(__riscv) && NPU_WALK_INVAL
  if (in_bytes >= NPU_WALK_INVAL_MIN && out_bytes >= NPU_WALK_INVAL_MIN) {
    clean_all();
    return;
  }
#endif
  clean_range(in, in_bytes);
  inval_for_wb(out, out_bytes);
}

// Tracks the resident X_mem slice so back-to-back GEMMs sharing X (e.g. Q -> K)
// can skip clean_range + NPU_LOAD_X.
struct XmemCache {
  const void* ptr;
  int words;
  bool valid;
};
inline XmemCache& xmem_cache() {
  static XmemCache c = {nullptr, 0, false};
  return c;
}
inline void xmem_invalidate() { xmem_cache().valid = false; }

// Wait for preceding CBOs/stores to drain without reading (and reallocating)
// the invalidated output buffer.
inline uintptr_t mem_idle_barrier(uintptr_t v) {
#if defined(__riscv)
  volatile uint32_t dummy = 0;
  uint32_t t = dummy;
  __asm__ volatile("and %0, %0, zero\n\tor %1, %1, %0" : "+r"(t), "+r"(v));
#endif
  return v;
}

inline void wb_setup(void* addr, uint32_t stride_bytes, uint32_t row_words, uint32_t rows) {
  op(NPU_SET, 0xA000, reinterpret_cast<uintptr_t>(addr));
  op(NPU_SET, 0xA001, stride_bytes);
  op(NPU_SET, 0xA002, row_words);
  op(NPU_SET, 0xA003, rows);
}

}  // namespace npu_hw

#endif  // PLATFORM_SW_PROJECT_NPU_HW_H_
