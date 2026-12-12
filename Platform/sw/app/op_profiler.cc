#include "op_profiler.h"

#include <stdio.h>

#include "perf.h"

uint64_t g_npu_cycles;
uint32_t g_npu_calls;

void op_profiler_reset(void) {
  g_npu_cycles = 0;
  g_npu_calls = 0;
}

void op_profiler_print(uint64_t inference_cycles) {
#if defined(OP_PROFILE) && OP_PROFILE
  const uint64_t other = inference_cycles - g_npu_cycles;
  printf("---- profile ----\n");
  printf("NPU path (FC + BMM, %u calls) cycles: ", (unsigned)g_npu_calls);
  perf_print_cycles(g_npu_cycles);
  printf("\nother ops cycles: ");
  perf_print_cycles(other);
  printf("\n");
#else
  (void)inference_cycles;
#endif
}
