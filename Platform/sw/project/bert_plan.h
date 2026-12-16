// AAML final project: skip work whose result cannot reach the model output.
//
// The planner looks at the graph once and, before each inference's first
// row-wise op, decides for every tensor how much of it is really needed:
//
//   B  The classifier reads only token 0 of the last layer (STRIDED_SLICE), so
//      after the last layer's K / V projections only row 0 is computed.
//   C  Padding tokens: if the mask makes every padded key's softmax entry
//      exactly 0 (checked with the real quantization tables, see Finalize),
//      the padded rows never reach a real row, so only rows 0..L-1 are computed
//      and attention runs over L keys.
//   A  If the attention-scale MUL gives the same int8 value for all 256
//      inputs, Q, K and Q*K^T are dead, every softmax row is the same, and so
//      is every row of P*V and of the output projection: they are computed
//      once and broadcast by the residual ADD.
//
// Each decision is proven from quantization parameters / the mask itself, so
// the int8 output is identical to the full computation for any input.
//
// Mechanism: every kernel of this model reads its shapes from the eval
// tensors' dims at Eval time. The wrapped Eval points those dims at the
// reduced shapes for the duration of the call (data stays where it is, stored
// compactly), and skips ops whose output is not needed at all.
#ifndef PLATFORM_SW_PROJECT_BERT_PLAN_H_
#define PLATFORM_SW_PROJECT_BERT_PLAN_H_

#include "tflm_ops.h"

#ifndef NPU_BERT_PLAN   // 0: run every op on its full shape (old behaviour)
#define NPU_BERT_PLAN 1
#endif
// 1: the graph analysis (StaticInit) and the plan for L == seq are built
// after the last wrapped op's Prepare (inside AllocateTensors, not timed);
// Invoke only checks the int8 mask. 0: built in the first Invoke (old way).
#ifndef NPU_PLAN_IN_PREPARE
#define NPU_PLAN_IN_PREPARE 1
#endif

namespace bertplan {

// Wrap the kernels of the ops above (call after registering them).
void Install(ProjectOpResolver* resolver);
// Host builds: the model buffer (the board uses g_model).
void SetModel(const void* model_data);
// Host builds: turn individual optimisations off (bit 0 = A, 1 = B, 2 = C).
void SetMask(unsigned enable_bits);

struct Stats {
  int inferences, last_L, last_flags, ops_dead, ops_reduced;
  int init;      // 0: never reached, 1: ok, -n: the n-th check in StaticInit failed
  int wrapped;   // kernels wrapped by Install()
  int entered;   // wrapped Evals seen (all inferences)
  int prepared;  // 1: the plan was set up in Prepare (NPU_PLAN_IN_PREPARE)
};
const Stats& GetStats();

// For the op running now: is its output read only by the next op, a
// single-row int8 BATCH_MATMUL (as its RHS, no adj)? Then that output may be
// left lazy (see fastops::LazyTr).
bool OutputFeedsGemv();
// For the op running now (a FULLY_CONNECTED writing `out`): is its output the
// RHS of a single-row int8 BATCH_MATMUL through RESHAPE -> TRANSPOSE? Returns
// that BATCH_MATMUL's op index, else -1.
int OutputIsGemvRhsVia(const void* out);
// Index of the op running now (-1 if unknown).
int CurrentOp();

}  // namespace bertplan

#endif  // PLATFORM_SW_PROJECT_BERT_PLAN_H_
