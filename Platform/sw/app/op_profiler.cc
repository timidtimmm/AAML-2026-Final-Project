#include "op_profiler.h"

#include <stdio.h>

#include "perf.h"
#if defined(OP_PROFILE) && OP_PROFILE
#include "bert_plan.h"
#endif

uint64_t g_npu_cycles;
uint32_t g_npu_calls;

void op_profiler_reset(void) {
  g_npu_cycles = 0;
  g_npu_calls = 0;
}

void op_profiler_print(uint64_t inference_cycles) {
#if defined(OP_PROFILE) && OP_PROFILE
  printf("---- profile ----\n");
  printf("NPU path (FC + BMM, %u calls) cycles: ", (unsigned)g_npu_calls);
  perf_print_cycles(g_npu_cycles);
  printf("\nother ops cycles: ");
  perf_print_cycles(inference_cycles - g_npu_cycles);
  printf("\n");
  {
    const bertplan::Stats& st = bertplan::GetStats();
    printf("bert_plan: init=%d wrapped=%d entered=%d inferences=%d flags=%d L=%d dead=%d reduced=%d\n",
           st.init, st.wrapped, st.entered, st.inferences, st.last_flags, st.last_L,
           st.ops_dead, st.ops_reduced);
  }
#else
  (void)inference_cycles;
#endif
}
