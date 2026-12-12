#ifndef PLATFORM_SW_APP_OP_PROFILER_H_
#define PLATFORM_SW_APP_OP_PROFILER_H_

// Measurement only. Build with APP_DEFINES += -DOP_PROFILE=1 (project.mk) to
// print, after each inference, the cycles spent inside the NPU path
// (npu_gemm_s8: cache clean, NPU load/run, readout + requantization) and in
// everything else.
//
// Note: a per-op TFLM MicroProfilerInterface object was tried here and hung
// the board every time (fine in RTL simulation); keep this file object-free.

#include <stdint.h>

extern uint64_t g_npu_cycles;
extern uint32_t g_npu_calls;

void op_profiler_reset(void);
void op_profiler_print(uint64_t inference_cycles);

#endif  // PLATFORM_SW_APP_OP_PROFILER_H_
