#include "op_profiler.h"

#include <stdio.h>

#include "perf.h"
#if defined(OP_PROFILE) && OP_PROFILE
#include "bert_plan.h"
#endif

uint64_t g_npu_cycles;
uint32_t g_npu_calls;
uint64_t g_op_cyc[11];
uint32_t g_op_n[11];

void op_profiler_reset(void) {
  g_npu_cycles = 0;
  g_npu_calls = 0;
  for (int k = 0; k < 11; ++k) { g_op_cyc[k] = 0; g_op_n[k] = 0; }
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
    static const char* nm[11] = {"ADD", "SUB", "MUL", "SQDIFF", "RSQRT", "MEAN",
                                 "SOFTMAX", "FC", "BMM", "TRANSPOSE", "RESHAPE"};
    uint64_t sum = 0;
    for (int k = 0; k < 11; ++k) {
      printf("op %-9s n=%3u cycles=", nm[k], (unsigned)g_op_n[k]);
      perf_print_cycles(g_op_cyc[k]);
      printf("\n");
      sum += g_op_cyc[k];
    }
    printf("op unwrapped+interp cycles=");
    perf_print_cycles(inference_cycles - sum);
    printf("\n");
  }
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
