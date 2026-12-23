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
  int fc_tr, fc_tr_checked;   // FC -> TRANSPOSE fusions (host check builds: compared)
  int bmm_tr, bmm_tr_checked;   // BATCH_MATMUL -> TRANSPOSE fusions
  int ln_fused, ln_checked;     // LayerNorm chains on the NPU (host check builds: compared)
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
// Inferences started so far (GetStats().inferences).
int InferenceCount();

// FC -> RESHAPE -> TRANSPOSE(0, 2, 1, 3) fusion. For the op running now (a
// FULLY_CONNECTED writing `out`, M x N): if its output only reaches such a
// TRANSPOSE ([1, M, H, D] -> [1, H, M, D]), and nothing still needed lives in
// that TRANSPOSE's output buffer, returns that buffer: the FC writes element
// (m, n) to dst[(n / D) * hstride + m * D + n % D] instead, then calls
// FcTransposedDone(), and the RESHAPE / TRANSPOSE of this inference are
// skipped. nullptr: write `out` as usual.
#ifndef NPU_FC_TRANSPOSE
#define NPU_FC_TRANSPOSE 1
#endif
int8_t* FcWritesTransposed(const void* out, int M, int N, int* D, int* hstride);
void FcTransposedDone(const int8_t* dst, size_t n);
#if FASTOPS_VERIFY
const int8_t* FusedKeep();   // host check builds: copy of what the FC wrote
#endif

// BATCH_MATMUL -> TRANSPOSE(0, 2, 1, 3) fusion. For the op running now (a
// BATCH_MATMUL whose output [1, H, M, D] only feeds such a TRANSPOSE) and the
// per-head GEMM writing `out` (M x N, N == D): where head h's element (m, n)
// goes instead, so that the BATCH_MATMUL's own buffer already holds the
// TRANSPOSE's result [1, M, H, D]: base + m * row_stride + n. The TRANSPOSE
// then only records a deferred copy (fastops::LazyCopy) of that buffer.
// Call BmmTransposedHead() after each head written this way.
#ifndef NPU_BMM_TRANSPOSE
#define NPU_BMM_TRANSPOSE 1
#endif
int8_t* BmmWritesTransposed(const void* out, int M, int N, int* row_stride);
void BmmTransposedHead();

// The residual ADD + LayerNorm on the NPU without writing x (fast_ops.h
// LnChain): 0 = run the ops one by one.
#ifndef NPU_LN_FUSE
#define NPU_LN_FUSE 1
#endif

// P.V with K % 8 != 0. The NPU reads rows of a multiple of 8 bytes, so P and
// the transposed V would be copied into padded rows before each head. Instead,
// when a SOFTMAX output P is only read by the next P.V BATCH_MATMUL, the
// SOFTMAX writes P directly in padded rows (SoftmaxPadsP, the real P is then
// not written) and the BATCH_MATMUL transposes V directly into padded rows.
#ifndef NPU_PV_PAD
#define NPU_PV_PAD 1
#endif
// SOFTMAX running now, output `out` = rows x depth: the buffer to write P to
// (row r at r * Kp, Kp = depth rounded up to 8, padding -128 = P's zero
// point), or nullptr.
int8_t* SoftmaxPadsP(const void* out, int rows, int depth);
// BATCH_MATMUL running now, P = `p`: the padded P written by the SOFTMAX, or nullptr.
const int8_t* PvPaddedP(const void* p, int rows, int depth);
// Buffer for the transposed V in padded rows (rows x Kp).
int8_t* PvPaddedW(int rows, int depth);

// Q*K^T -> chain(MUL/ADD) -> SOFTMAX fusion: Q*K^T applies the chain via
// QSTART's 256-entry output LUT and writes 4-byte-padded rows directly to a
// contiguous buffer for SOFTMAX (sm_in_pad4 = 1).
#ifndef NPU_QKT_CHAIN
#define NPU_QKT_CHAIN 1
#endif
int8_t* BmmFusesChain(const void* out, int M, int N, int* row_stride, const uint8_t** lut);
void BmmChainHead();
const int8_t* SoftmaxPaddedIn(const void* in, int rows, int depth);

// FC -> FC pairs where the second one can skip all-zero input columns
// (npu_gemm_skip_s8). OutputFeedsSkipFc: for the op running now (a
// FULLY_CONNECTED writing `out`, N values per row): index of the next op if it
// is such an FC and the only reader of `out`, else -1. TransposedWeights: for
// the op running now, its weights W[n][k] stored as WT[k][n] with 512 bytes per
// k (built in Prepare), or nullptr.
int OutputFeedsSkipFc(const void* out, int N);
const int8_t* TransposedWeights(const int8_t* filter, int N, int K);

// Precomputed int32 bias + x_off * sum_k W[n][k] built once in Prepare/StaticInit.
const int32_t* FoldedBias(const int8_t* filter, const int32_t* bias, int N, int K,
                          int32_t x_off, int32_t w_off);

}  // namespace bertplan

#endif  // PLATFORM_SW_PROJECT_BERT_PLAN_H_
