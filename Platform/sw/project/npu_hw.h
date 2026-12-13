#ifndef PLATFORM_SW_PROJECT_NPU_HW_H_
#define PLATFORM_SW_PROJECT_NPU_HW_H_

// NPU instruction helpers shared by npu_gemm.cc (GEMM) and fast_ops.h (VEC).
// See Platform/hw/srcs/NPU.v for the instruction set.

#include <stddef.h>
#include <stdint.h>

#include "cbo.h"
#include "cfu.h"

#define NPU_LOAD_X 1   // rs1 = addr, rs2 = words (rs2[31] = 1: into B_mem)
#define NPU_LOAD_W 2   // rs1 = addr, rs2 = (lanes << 16) | Kw
#define NPU_RUN    3   // rs1 = M | (ones << 16), rs2 = Kw
#define NPU_READ_C 4   // rs1 = m, rs2 = lane
#define NPU_READ_Q 5   // rs1 = m, rs2 = group -> 4 requantized int8 (lanes 4g..4g+3)
#define NPU_SET    6   // rs1 = selector, rs2 = value
#define NPU_VEC    7   // rs1 = 0 start, 1 next 4 element-wise results, 2 stop

namespace npu_hw {

constexpr uintptr_t kLine = 32;  // D-cache line

inline uint32_t op(uint32_t f3, uintptr_t a, uintptr_t b) {
  switch (f3) {  // funct3 has to be a compile-time constant in the instruction
    case NPU_LOAD_X: return cfu_raw_op(NPU_LOAD_X, 0, a, b);
    case NPU_LOAD_W: return cfu_raw_op(NPU_LOAD_W, 0, a, b);
    case NPU_RUN:    return cfu_raw_op(NPU_RUN, 0, a, b);
    case NPU_READ_Q: return cfu_raw_op(NPU_READ_Q, 0, a, b);
    case NPU_SET:    return cfu_raw_op(NPU_SET, 0, a, b);
    case NPU_VEC:    return cfu_raw_op(NPU_VEC, 0, a, b);
    default:         return cfu_raw_op(NPU_READ_C, 0, a, b);
  }
}

// The NPU reads DDR directly: write back anything the CPU still has dirty in the D-cache.
inline void clean_range(const void* p, size_t bytes) {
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

}  // namespace npu_hw

#endif  // PLATFORM_SW_PROJECT_NPU_HW_H_
