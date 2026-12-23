// AAML final project: see bert_plan.h for what this does and why it is exact.
#include "bert_plan.h"
#if defined(OP_PROFILE) && OP_PROFILE
#include "op_profiler.h"
#include "perf.h"
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#if defined(HOST_SIM)
#include <stdio.h>
#endif

#include "tensorflow/lite/c/builtin_op_data.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_allocator.h"
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_graph.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/schema/schema_utils.h"

#include "fast_ops.h"
#include "npu_hw.h"

extern "C" const uint8_t g_model[] __attribute__((weak));

namespace bertplan {
namespace {

using tflite::BuiltinOperator;
using tflite::BuiltinOperator_ADD;
using tflite::BuiltinOperator_BATCH_MATMUL;
using tflite::BuiltinOperator_FULLY_CONNECTED;
using tflite::BuiltinOperator_MEAN;
using tflite::BuiltinOperator_MUL;
using tflite::BuiltinOperator_RESHAPE;
using tflite::BuiltinOperator_RSQRT;
using tflite::BuiltinOperator_SOFTMAX;
using tflite::BuiltinOperator_SQUARED_DIFFERENCE;
using tflite::BuiltinOperator_STRIDED_SLICE;
using tflite::BuiltinOperator_SUB;
using tflite::BuiltinOperator_TRANSPOSE;

constexpr int kMaxOps = 512;
constexpr int kMaxT = 1024;
constexpr int kR = 6;       // max rank
constexpr int kSlots = 4;   // max inputs per op
constexpr int kMaxBlk = 32;

// Same layout as TfLiteIntArray with room for kR dims.
struct Dims {
  int size;
  int data[kR];
};

struct TInfo {
  int8_t rank;
  bool is_const;
  bool int8;
  int16_t producer;
  int16_t D[kR];
};
struct OInfo {
  int16_t code;
  int8_t nin;
  int8_t wrapped;
  int16_t in[kSlots];
  int16_t out;
};
// One attention block: BMM(Q,K) -> chain of elementwise ops -> SOFTMAX -> BMM(P,V)
struct Blk {
  int16_t smx, pv, qkt;
  int16_t chain[4];      // forward order; chain[0] consumes the Q*K^T output
  int8_t xslot[4];       // which input of chain[k] is the data
  int8_t n;
  int16_t mask_t;        // mask tensor added in the chain (-1: none)
  bool const_first;      // chain[0] gives one value for every input (A)
  bool c_valid;          // cache of the C proof for (c_mv, c_mp)
  int16_t c_mv, c_mp;
  bool c_ok;
  bool lut_valid;
  int8_t lut_mv;
  uint8_t lut[256];
};

// ---- static (once) ----
const tflite::Model* g_m;
bool g_static_done, g_static_ok;
int g_nops, g_nt, g_seq, g_fin = -1, g_nblk;
TInfo T[kMaxT];
OInfo O[kMaxOps];
Blk Bk[kMaxBlk];
tflite::NodeAndRegistration* g_nodes;
TfLiteEvalTensor* g_evals;
int16_t g_cons1[kMaxT];   // a consumer op (or -1); -2 if more than one
int16_t g_last[kMaxT];    // last op reading the tensor (-1: none; g_nops: graph output)
int8_t g_fuse_ok[kMaxOps];   // FC -> TRANSPOSE fusion allowed at op i: 0 not checked, 1 yes, 2 no
int16_t g_pv_bmm[kMaxOps];   // SOFTMAX at op i: the P.V BATCH_MATMUL reading P padded, 0 unchecked, -1 none
int g_fuse_inf = -1, g_fuse_r = -1, g_fuse_t = -1;   // RESHAPE / TRANSPOSE already done by the FC
int g_f2_inf = -1, g_f2_t = -1, g_f2_heads = 0, g_f2_h = 0;   // BMM -> TRANSPOSE
size_t g_f2_n;
#if FASTOPS_VERIFY
int8_t g_f2_shadow[1 << 16];   // host check: the fused layout goes here, the normal one to the tensor
#endif
#if FASTOPS_VERIFY
int8_t g_fuse_keep[1 << 16];   // host check: what the FC wrote (its normal output may overlap it)
size_t g_fuse_n;
#endif

// Folded bias: bias[n] + x_off * sum_k W[n][k] precomputed in StaticInit
constexpr int kMaxFoldedBias = 45056;
struct FoldedEntry {
  const int8_t* filter;
  const int32_t* bias;
  int N, K;
  int32_t x_off;
  const int32_t* folded;
};
int32_t g_fb_pool[kMaxFoldedBias];
int g_fb_used;
FoldedEntry g_fb[kMaxOps];
int16_t g_fb_op[kMaxOps];   // op index -> index in g_fb, or -1
int g_nfb;

// FCs that can skip all-zero input columns: WT[k][n] copies of their weights
#if NPU_FC_SKIP
constexpr int kMaxSkipFc = 8, kSkipN = 512, kSkipK = 2048;
struct SkipFc {
  const int8_t* filter;
  int N, K;
};
SkipFc g_sf[kMaxSkipFc];
alignas(4096) int8_t g_sf_wt[kMaxSkipFc][kSkipK * kSkipN];
int g_nsf;
#endif
int8_t g_sf_op[kMaxOps];   // op index -> index in g_sf, or -1

// Q*K^T -> chain -> SOFTMAX fusion state
alignas(32) int8_t g_qkt_pad[8 * 128 * 128];
int g_qkt_inf = -1, g_qkt_blk = -1, g_qkt_h = 0, g_qkt_heads = 0, g_qkt_M = 0, g_qkt_N = 0, g_qkt_smx = -1;

// ---- per inference ----
int16_t N[kMaxT][kR];
uint8_t needed[kMaxT];
int16_t S[kMaxT][kR];
uint8_t U[kMaxT];          // bit a: values identical along axis a (stored size 1)
uint8_t dead[kMaxOps], cmul[kMaxOps], has_view[kMaxOps], skipv[kMaxOps];
int16_t kcut[kMaxOps];
Dims V[kMaxOps][kSlots + 1];   // input views, [kSlots] = output
bool g_active, g_finalized;
int g_last_idx = -1, g_fin_at;
unsigned g_enable = 7;
Stats g_stats;

inline bool IsElementwise(int c) {
  return c == BuiltinOperator_ADD || c == BuiltinOperator_SUB || c == BuiltinOperator_MUL ||
         c == BuiltinOperator_SQUARED_DIFFERENCE || c == BuiltinOperator_RSQRT;
}
inline bool IsWrapped(int c) {
  return IsElementwise(c) || c == BuiltinOperator_MEAN || c == BuiltinOperator_SOFTMAX ||
         c == BuiltinOperator_FULLY_CONNECTED || c == BuiltinOperator_BATCH_MATMUL ||
         c == BuiltinOperator_TRANSPOSE || c == BuiltinOperator_RESHAPE;
}

int64_t Prod(const int16_t* d, int a, int b) {   // d[a..b-1]
  int64_t p = 1;
  for (int i = a; i < b; ++i) p *= d[i];
  return p;
}
const int32_t* ConstI32(int t) {
  if (t < 0 || !T[t].is_const) return nullptr;
  return static_cast<const int32_t*>(g_evals[t].data.data);
}
int8_t ConstScalarI8(int t, bool* ok) {
  if (t < 0 || !T[t].is_const || !T[t].int8 || Prod(T[t].D, 0, T[t].rank) != 1) {
    *ok = false;
    return 0;
  }
  return *static_cast<const int8_t*>(g_evals[t].data.data);
}

// ---- exact int8 ADD / MUL, same parameters as the kernels ----
int8_t EvalBin(int op, int xslot, int8_t x, int8_t y) {
  const int8_t a = xslot == 0 ? x : y, b = xslot == 0 ? y : x;
  const TfLiteNode& node = g_nodes[op].node;
  if (O[op].code == BuiltinOperator_ADD) {
    const auto* d = static_cast<const tflite::OpDataAdd*>(node.user_data);
    tflite::ArithmeticParams p = {};
    p.left_shift = d->left_shift;
    p.input1_offset = d->input1_offset;
    p.input1_multiplier = d->input1_multiplier;
    p.input1_shift = d->input1_shift;
    p.input2_offset = d->input2_offset;
    p.input2_multiplier = d->input2_multiplier;
    p.input2_shift = d->input2_shift;
    p.output_offset = d->output_offset;
    p.output_multiplier = d->output_multiplier;
    p.output_shift = d->output_shift;
    p.quantized_activation_min = d->output_activation_min;
    p.quantized_activation_max = d->output_activation_max;
    return tflite::reference_integer_ops::AddFunc(a, b, p);
  }
  const auto* d = static_cast<const tflite::OpDataMul*>(node.user_data);
  tflite::ArithmeticParams p = {};
  p.quantized_activation_min = d->output_activation_min;
  p.quantized_activation_max = d->output_activation_max;
  p.input1_offset = -d->input1_zero_point;
  p.input2_offset = -d->input2_zero_point;
  p.output_offset = d->output_zero_point;
  p.output_multiplier = d->output_multiplier;
  p.output_shift = d->output_shift;
  int8_t o;
  tflite::reference_integer_ops::MulElementwise(1, p, &a, &b, &o);
  return o;
}
// Range of chain op k over inputs [*lo, *hi], other operand y.
// Quantized int8 ADD and MUL are monotonic in x for fixed y, so the range is
// determined by the two endpoints.
void RangeBin(int op, int xslot, int8_t y, int* lo, int* hi) {
  const int v0 = EvalBin(op, xslot, (int8_t)*lo, y);
  const int v1 = EvalBin(op, xslot, (int8_t)*hi, y);
  int mn = v0 < v1 ? v0 : v1;
  int mx = v0 > v1 ? v0 : v1;
#if FASTOPS_VERIFY
  int rmn = 127, rmx = -128;
  for (int x = *lo; x <= *hi; ++x) {
    const int v = EvalBin(op, xslot, (int8_t)x, y);
    if (v < rmn) rmn = v;
    if (v > rmx) rmx = v;
  }
  if (mn != rmn || mx != rmx) {
    fprintf(stderr, "RangeBin monotonicity mismatch: got [%d,%d] want [%d,%d]\n", mn, mx, rmn, rmx);
    abort();
  }
#endif
  *lo = mn;
  *hi = mx;
}

// WT[k][n] = W[n][k], 512 bytes per k. In blocks of 32 x 32 through a local
// buffer: the rows of W are 2048 bytes apart, which is one D-cache way, so
// each source and destination line is touched only once.
#if NPU_FC_SKIP
void TransposeWeights(const int8_t* w, int N, int K, int8_t* wt) {
  constexpr int B = 32;
  alignas(32) uint32_t buf[B][B / 4];
  for (int n0 = 0; n0 < N; n0 += B) {
    for (int k0 = 0; k0 < K; k0 += B) {
      for (int r = 0; r < B; ++r) {
        const uint32_t* s = reinterpret_cast<const uint32_t*>(w + (size_t)(n0 + r) * K + k0);
        for (int c = 0; c < B / 4; ++c) buf[r][c] = s[c];
      }
      // 4 x 4 bytes at a time: words p, q, r, s (4 rows) -> 4 columns
      constexpr uint32_t E = 0x00ff00ffu;
      constexpr int S = kSkipN / 4;
      for (int c = 0; c < B / 4; ++c) {
        uint32_t* d = reinterpret_cast<uint32_t*>(wt + (size_t)(k0 + 4 * c) * kSkipN + n0);
        for (int j = 0; j < 4; ++j) npu_hw::zero_lines(d + j * S, B);
        for (int i = 0; i < B / 4; ++i, ++d) {
          const uint32_t p = buf[4 * i][c], q = buf[4 * i + 1][c], r = buf[4 * i + 2][c], s = buf[4 * i + 3][c];
          const uint32_t pq0 = (p & E) | ((q & E) << 8), pq1 = ((p >> 8) & E) | (q & ~E);
          const uint32_t rs0 = (r & E) | ((s & E) << 8), rs1 = ((r >> 8) & E) | (s & ~E);
          d[0] = (pq0 & 0xffffu) | (rs0 << 16);
          d[S] = (pq1 & 0xffffu) | (rs1 << 16);
          d[2 * S] = (pq0 >> 16) | (rs0 & 0xffff0000u);
          d[3 * S] = (pq1 >> 16) | (rs1 & 0xffff0000u);
        }
      }
    }
  }
}
#endif

// Find FC(i-1) -> FC(i) pairs where FC(i) reads nothing else, its input zero
// point is -128 and its weights are symmetric, and store WT for them.
void BuildSkipFcs() {
  for (int i = 0; i < g_nops; ++i) g_sf_op[i] = -1;
#if NPU_FC_SKIP
  g_nsf = 0;
  for (int i = 1; i < g_nops && g_nsf < kMaxSkipFc; ++i) {
    if (g_fb_op[i] < 0 || O[i - 1].code != BuiltinOperator_FULLY_CONNECTED) continue;
    const FoldedEntry& e = g_fb[g_fb_op[i]];   // int8, constant symmetric weights
    const int x = O[i].in[0], y = O[i].out;
    if (O[i - 1].out != x || g_cons1[x] != i || e.x_off != 128) continue;
    if (e.K < 1024 || e.K > kSkipK || (e.K & 31) != 0 || e.N > kSkipN || (e.N & 31) != 0 ||
        ((uintptr_t)e.filter & 3) != 0)
      continue;
    // the output goes to the FC's own buffer (no RESHAPE / TRANSPOSE fusion)
    if (g_cons1[y] >= 0 && O[g_cons1[y]].code == BuiltinOperator_RESHAPE) continue;
    TransposeWeights(e.filter, e.N, e.K, g_sf_wt[g_nsf]);
    g_sf[g_nsf] = {e.filter, e.N, e.K};
    g_sf_op[i] = (int8_t)g_nsf++;
  }
  if (g_nsf > 0) npu_hw::clean_all();   // the NPU reads WT from DDR
#endif
}

// ---------------------------------------------------------------------------
bool StaticInit(TfLiteContext* ctx) {
  if (!g_m) {
    if (!g_model) { g_stats.init = -1; return false; }
    g_m = tflite::GetModel(g_model);
  }
  if (!g_m || !g_m->subgraphs() || g_m->subgraphs()->size() < 1) { g_stats.init = -2; return false; }
  const tflite::SubGraph* sg = g_m->subgraphs()->Get(0);
  g_nt = sg->tensors()->size();
  g_nops = sg->operators()->size();
  if (g_nt > kMaxT || g_nops > kMaxOps) { g_stats.init = -3; return false; }

  tflite::MicroGraph& graph = tflite::GetMicroContext(ctx)->graph();
  g_nodes = graph.GetAllocations()[0].node_and_registrations;
  g_evals = graph.GetAllocations()[0].tensors;

  for (int t = 0; t < g_nt; ++t) {
    const tflite::Tensor* ft = sg->tensors()->Get(t);
    TInfo& ti = T[t];
    ti.producer = -1;
    g_cons1[t] = -1;
    g_last[t] = -1;
    ti.rank = ft->shape() ? (int8_t)ft->shape()->size() : 0;
    if (ti.rank > kR) { g_stats.init = -4; return false; }
    for (int a = 0; a < ti.rank; ++a) ti.D[a] = (int16_t)ft->shape()->Get(a);
    const tflite::Buffer* buf = g_m->buffers()->Get(ft->buffer());
    ti.is_const = buf && buf->data() && buf->data()->size() > 0;
    ti.int8 = ft->type() == tflite::TensorType_INT8;
    // dims in the eval tensor must agree (they are what the kernels read)
    if (g_evals[t].dims && g_evals[t].dims->size == ti.rank)
      for (int a = 0; a < ti.rank; ++a)
        if (g_evals[t].dims->data[a] != ti.D[a]) { g_stats.init = -5; return false; }
  }
  for (int i = 0; i < g_nops; ++i) {
    const tflite::Operator* op = sg->operators()->Get(i);
    OInfo& oi = O[i];
    oi.code = (int16_t)tflite::GetBuiltinCode(g_m->operator_codes()->Get(op->opcode_index()));
    if (!op->outputs() || op->outputs()->size() != 1) { g_stats.init = -6; return false; }
    oi.nin = op->inputs() ? (int8_t)op->inputs()->size() : 0;
    if (oi.nin > kSlots) { g_stats.init = -7; return false; }
    for (int j = 0; j < kSlots; ++j) oi.in[j] = j < oi.nin ? (int16_t)op->inputs()->Get(j) : -1;
    oi.out = (int16_t)op->outputs()->Get(0);
    oi.wrapped = IsWrapped(oi.code);
    T[oi.out].producer = (int16_t)i;
    for (int j = 0; j < oi.nin; ++j) {
      const int t = oi.in[j];
      if (t < 0) continue;
      g_cons1[t] = (g_cons1[t] == -1) ? (int16_t)i : (int16_t)-2;
      g_last[t] = (int16_t)i;
    }
    // node order must match the flatbuffer order
    if (g_nodes[i].node.outputs->data[0] != oi.out) { g_stats.init = -8; return false; }
  }

  if (sg->outputs())
    for (unsigned k = 0; k < sg->outputs()->size(); ++k) g_last[sg->outputs()->Get(k)] = (int16_t)g_nops;
  for (int i = 0; i < g_nops; ++i) g_fuse_ok[i] = 0;
  for (int i = 0; i < g_nops; ++i) g_pv_bmm[i] = 0;

  // attention blocks
  g_nblk = 0;
  g_seq = 0;
  int mask_t = -1;
  for (int s = 0; s < g_nops; ++s) {
    if (O[s].code != BuiltinOperator_SOFTMAX) continue;
    if (g_nblk == kMaxBlk) { g_stats.init = -9; return false; }
    Blk& b = Bk[g_nblk];
    b.smx = (int16_t)s;
    b.pv = -1;
    b.qkt = -1;
    b.n = 0;
    b.mask_t = -1;
    b.const_first = false;
    b.c_valid = false;
    b.lut_valid = false;
    const int L = T[O[s].out].D[T[O[s].out].rank - 1];
    int16_t rev[4];
    int8_t revx[4];
    int n = 0;
    int t = O[s].in[0];
    bool ok = true;
    for (;;) {
      const int p = T[t].producer;
      if (p < 0) { ok = false; break; }
      if (O[p].code == BuiltinOperator_BATCH_MATMUL) break;
      if ((O[p].code != BuiltinOperator_ADD && O[p].code != BuiltinOperator_MUL) || O[p].nin != 2 ||
          n == 4 || g_cons1[t] != (n == 0 ? s : rev[n - 1])) { ok = false; break; }
      // data input: the one that is neither a constant scalar nor the mask
      int xs = -1, ms = -1;
      for (int j = 0; j < 2; ++j) {
        const int u = O[p].in[j];
        bool sc = true;
        ConstScalarI8(u, &sc);
        if (sc) continue;
        const TInfo& ui = T[u];
        bool maskish = !ui.is_const && ui.int8 && ui.rank >= 1 && ui.D[ui.rank - 1] == L &&
                       Prod(ui.D, 0, ui.rank - 1) == 1;
        if (maskish && xs != -1) { ms = j; continue; }
        if (xs == -1) xs = j; else if (maskish) { ms = xs; xs = j; } else { ok = false; }
      }
      if (!ok || xs < 0) { ok = false; break; }
      if (ms >= 0) {
        if (b.mask_t >= 0) { ok = false; break; }
        b.mask_t = O[p].in[ms];
      }
      for (int j = 0; j < 2; ++j)
        if (!T[O[p].in[j]].int8) ok = false;
      rev[n] = (int16_t)p;
      revx[n] = (int8_t)xs;
      ++n;
      t = O[p].in[xs];
    }
    // P*V: the softmax output feeds exactly one BMM, as LHS, not transposed
    const int c = g_cons1[O[s].out];
    if (ok && c >= 0 && O[c].code == BuiltinOperator_BATCH_MATMUL && O[c].in[0] == O[s].out) {
      const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[c].node.builtin_data);
      if (bp && !bp->adj_x) b.pv = (int16_t)c;
    }
    if (!ok || n == 0) b.n = 0;
    else {
      b.n = (int8_t)n;
      for (int k = 0; k < n; ++k) {
        b.chain[k] = rev[n - 1 - k];
        b.xslot[k] = revx[n - 1 - k];
      }
      const int qp = (t >= 0) ? T[t].producer : -1;
      if (qp >= 0 && O[qp].code == BuiltinOperator_BATCH_MATMUL && T[t].int8 && T[t].rank == 4 &&
          g_cons1[t] == b.chain[0] && g_last[t] == b.chain[0]) {
        bool cok = true;
        for (int k = 0; k < n && cok; ++k) {
          const int cop = b.chain[k];
          const int next_op = (k + 1 < n) ? b.chain[k + 1] : s;
          const int cout = O[cop].out;
          if (!O[cop].wrapped || T[cout].is_const || !T[cout].int8 || T[cout].rank != 4 ||
              g_cons1[cout] != next_op || g_last[cout] != next_op || !g_nodes[cop].node.user_data)
            cok = false;
        }
        if (cok) b.qkt = (int16_t)qp;
      }
      // A: does chain[0] give one value whatever its data input is?
      const int c0 = b.chain[0];
      bool sc = true;
      const int8_t y = ConstScalarI8(O[c0].in[1 - b.xslot[0]], &sc);
      if (sc) {
        int lo = -128, hi = 127;
        RangeBin(c0, b.xslot[0], y, &lo, &hi);
        b.const_first = (lo == hi);
      }
    }
    if (b.mask_t >= 0) {
      if (mask_t >= 0 && mask_t != b.mask_t) b.mask_t = -2;   // more than one mask: no C
      else mask_t = b.mask_t;
      if (T[b.mask_t].producer > g_fin) g_fin = T[b.mask_t].producer;
    }
    if (!g_seq) g_seq = L;
    ++g_nblk;
  }

  // Fold x_off * sum_k W[n][k] into FC int32 bias once during StaticInit (Prepare).
  g_fb_used = 0;
  g_nfb = 0;
  for (int i = 0; i < g_nops; ++i) g_fb_op[i] = -1;
  for (int i = 0; i < g_nops; ++i) {
    if (O[i].code != BuiltinOperator_FULLY_CONNECTED || O[i].nin < 2) continue;
    const int in0 = O[i].in[0], w = O[i].in[1], b = (O[i].nin >= 3) ? O[i].in[2] : -1;
    if (in0 < 0 || w < 0 || !T[in0].int8 || !T[w].is_const || !T[w].int8 || T[w].rank != 2) continue;
    const tflite::Tensor* fw = sg->tensors()->Get(w);
    const tflite::Tensor* fi = sg->tensors()->Get(in0);
    if (fw->quantization() && fw->quantization()->zero_point() &&
        fw->quantization()->zero_point()->size() > 0 &&
        fw->quantization()->zero_point()->Get(0) != 0)
      continue;
    if (!fi->quantization() || !fi->quantization()->zero_point() ||
        fi->quantization()->zero_point()->size() < 1)
      continue;
    const int32_t x_off = -fi->quantization()->zero_point()->Get(0);
    if (x_off == 0) continue;
    const int8_t* w_ptr = static_cast<const int8_t*>(g_evals[w].data.data);
    const int32_t* bias_ptr = (b >= 0) ? ConstI32(b) : nullptr;
    if (!w_ptr || (b >= 0 && !bias_ptr)) continue;
    const int N = T[w].D[0], K = T[w].D[1];
    if (g_fb_used + N > kMaxFoldedBias) break;
    int32_t* dst = g_fb_pool + g_fb_used;
    const bool use_npu_sum = T[w].is_const && (((uintptr_t)w_ptr & 3) == 0) &&
                             (K & 7) == 0 && K >= 8 && K / 4 <= 512 && N >= 24 &&
                             (!g_model || reinterpret_cast<const uint8_t*>(w_ptr) >= g_model);
    if (use_npu_sum) {
      const int kw = K / 4;
      const int tiles = (N + 23) / 24;
      for (int t = 0; t < tiles; ++t) {
        const int n0 = t * 24;
        const int nl = (N - n0 < 24) ? (N - n0) : 24;
        const uint32_t b = (uint32_t)(t & 1);
        if (t == 0) {
          npu_hw::op(NPU_LOAD_W, (uintptr_t)w_ptr, ((uintptr_t)nl << 16) | (uint32_t)kw);
          npu_hw::op(NPU_RUN, (1u << 16), (uint32_t)kw);
        }
        if (t + 1 < tiles) {
          const int n1 = (t + 1) * 24;
          const int nl1 = (N - n1 < 24) ? (N - n1) : 24;
          const uint32_t b1 = (uint32_t)((t + 1) & 1);
          npu_hw::op(NPU_LOAD_W, (uintptr_t)(w_ptr + (size_t)n1 * K),
                     ((uintptr_t)nl1 << 16) | (uint32_t)kw | (b1 << 24));
          npu_hw::op(NPU_RUN, (1u << 16) | (b1 << 18) | (b1 << 19), (uint32_t)kw);
        }
        const uint32_t cbank = b << 9;
        for (int l = 0; l < nl; ++l) {
          const int32_t sw = (int32_t)npu_hw::op(NPU_READ_C, cbank, (uintptr_t)l);
          dst[n0 + l] = (bias_ptr ? bias_ptr[n0 + l] : 0) + x_off * sw;
        }
      }
    } else {
      for (int n = 0; n < N; ++n) {
        const int8_t* wr = w_ptr + (size_t)n * K;
        int32_t sw = 0;
        for (int k = 0; k < K; ++k) sw += wr[k];
        dst[n] = (bias_ptr ? bias_ptr[n] : 0) + x_off * sw;
      }
    }
    g_fb_op[i] = (int16_t)g_nfb;
    g_fb[g_nfb++] = {w_ptr, bias_ptr, N, K, x_off, dst};
    g_fb_used += N;
  }

  BuildSkipFcs();
  g_stats.init = 1;
  return true;
}

// C: are the padded keys (mask value mp) exactly 0 after softmax, for any
// scores, while the real keys use mask value mv?
bool ProveC(Blk& b, int8_t mv, int8_t mp) {
  if (b.c_valid && b.c_mv == mv && b.c_mp == mp) return b.c_ok;
  b.c_valid = true;
  b.c_mv = mv;
  b.c_mp = mp;
  b.c_ok = false;
  if (b.n == 0 || b.mask_t < 0 || b.pv < 0) return false;
  int vlo = -128, vhi = 127, plo = -128, phi = 127;
  for (int k = 0; k < b.n; ++k) {
    const int op = b.chain[k], xs = b.xslot[k], ot = O[op].in[1 - xs];
    if (ot == b.mask_t) {
      RangeBin(op, xs, mv, &vlo, &vhi);
      RangeBin(op, xs, mp, &plo, &phi);
    } else {
      bool sc = true;
      const int8_t y = ConstScalarI8(ot, &sc);
      if (!sc) return false;
      RangeBin(op, xs, y, &vlo, &vhi);
      RangeBin(op, xs, y, &plo, &phi);
    }
  }
  // softmax: d = row_max - x; entries with -d < diff_min give exp 0 (output
  // -128, nothing added to the sum). Row max >= vlo (key 0 is real).
  const auto* sp = static_cast<const tflite::SoftmaxParams*>(g_nodes[b.smx].node.user_data);
  if (!sp || sp->diff_min > 0) return false;
  const int n_valid = (-sp->diff_min + 1 < 256) ? -sp->diff_min + 1 : 256;
#if defined(HOST_SIM) && BERTPLAN_TRACE
  fprintf(stderr, "C proof smx=%d mv=%d mp=%d valid=[%d,%d] pad=[%d,%d] n_valid=%d\n", b.smx, mv, mp, vlo, vhi, plo, phi, n_valid);
#endif
  if (vlo - phi < n_valid) return false;
  // softmax output: int8 with zero point -128, so -128 means exactly 0 in P*V
  const tflite::SubGraph* sg = g_m->subgraphs()->Get(0);
  const tflite::Tensor* so = sg->tensors()->Get(O[b.smx].out);
  if (!so->quantization() || !so->quantization()->zero_point() ||
      so->quantization()->zero_point()->size() < 1 || so->quantization()->zero_point()->Get(0) != -128)
    return false;
  b.c_ok = true;
  return true;
}

// ---- needs (backward) ----
void Merge(int t, const int16_t* need) {
  if (t < 0) return;
  if (!needed[t]) {
    needed[t] = 1;
    memcpy(N[t], need, sizeof(int16_t) * kR);
    return;
  }
  for (int a = 0; a < T[t].rank; ++a)
    if (need[a] > N[t][a]) N[t][a] = need[a];
}
void MergeFull(int t) {
  if (t >= 0) Merge(t, T[t].D);
}

void Backward(bool en_b) {
  memset(needed, 0, sizeof(needed[0]) * g_nt);
  const tflite::SubGraph* sg = g_m->subgraphs()->Get(0);
  for (unsigned k = 0; k < sg->outputs()->size(); ++k) MergeFull(sg->outputs()->Get(k));
  int16_t need[kR];
  for (int i = g_nops - 1; i >= 0; --i) {
    const OInfo& op = O[i];
    const int o = op.out;
    if (!needed[o]) { dead[i] = 1; continue; }
    dead[i] = 0;
    const int16_t* No = N[o];
    const int ro = T[o].rank;
    switch (op.code) {
      case BuiltinOperator_ADD: case BuiltinOperator_SUB: case BuiltinOperator_MUL:
      case BuiltinOperator_SQUARED_DIFFERENCE: case BuiltinOperator_RSQRT:
      case tflite::BuiltinOperator_TANH: case tflite::BuiltinOperator_QUANTIZE:
      case tflite::BuiltinOperator_DEQUANTIZE: case tflite::BuiltinOperator_CAST:
        for (int j = 0; j < op.nin; ++j) {
          const int t = op.in[j];
          if (t < 0) continue;
          if (cmul[i] && !T[t].is_const) continue;   // A: the result does not depend on it
          const int ri = T[t].rank;
          if (ri > ro) { MergeFull(t); continue; }
          for (int a = 0; a < ri; ++a) need[a] = T[t].D[a] == 1 ? 1 : No[a + ro - ri];
          Merge(t, need);
        }
        break;
      case BuiltinOperator_FULLY_CONNECTED: {
        const int t = op.in[0];
        const int ri = T[t].rank;
        bool ok = Prod(T[t].D, 0, ri - 1) == Prod(T[o].D, 0, ro - 1);
        for (int a = 0; ok && a < ri - 1; ++a) {
          const int ao = a + (ro - 1) - (ri - 1);
          if (ao >= 0) need[a] = No[ao];
          else if (T[t].D[a] == 1) need[a] = 1;
          else ok = false;
        }
        need[ri - 1] = T[t].D[ri - 1];
        if (ok) Merge(t, need); else MergeFull(t);
        for (int j = 1; j < op.nin; ++j) MergeFull(op.in[j]);
        break;
      }
      case BuiltinOperator_BATCH_MATMUL: {
        const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[i].node.builtin_data);
        for (int side = 0; side < 2; ++side) {
          const int t = op.in[side];
          const int r = T[t].rank;
          const bool adj = side == 0 ? bp->adj_x : bp->adj_y;
          // lhs: rows (M) / cols (K);  rhs: rows (K) / cols (N)
          const int ax_out = side == 0 ? (adj ? r - 1 : r - 2) : (adj ? r - 2 : r - 1);
          const int ax_k = side == 0 ? (adj ? r - 2 : r - 1) : (adj ? r - 1 : r - 2);
          for (int a = 0; a < r - 2; ++a) {
            const int ao = a + ro - r;
            need[a] = T[t].D[a] == 1 ? 1 : No[ao];
          }
          need[ax_out] = No[side == 0 ? ro - 2 : ro - 1];
          need[ax_k] = (kcut[i] && kcut[i] < T[t].D[ax_k]) ? kcut[i] : T[t].D[ax_k];
          Merge(t, need);
        }
        break;
      }
      case BuiltinOperator_SOFTMAX:
        Merge(op.in[0], No);
        break;
      case BuiltinOperator_TRANSPOSE: {
        const int32_t* perm = ConstI32(op.in[1]);
        const int t = op.in[0];
        if (!perm || T[t].rank != ro) { MergeFull(t); MergeFull(op.in[1]); break; }
        for (int k = 0; k < ro; ++k) need[perm[k]] = No[k];
        Merge(t, need);
        MergeFull(op.in[1]);
        break;
      }
      case BuiltinOperator_RESHAPE: {
        const int t = op.in[0];
        const int ri = T[t].rank;
        // one reduced output axis, all axes outside it of size 1
        int tr = -1;
        bool ok = true;
        for (int a = 0; a < ro; ++a)
          if (No[a] < T[o].D[a]) { if (tr >= 0) ok = false; tr = a; }
        memcpy(need, T[t].D, sizeof(need));
        if (ok && tr >= 0) {
          ok = Prod(T[o].D, 0, tr) == 1;
          const int64_t inner = Prod(T[o].D, tr + 1, ro);
          int ai = -1;
          for (int a = 0; ok && a < ri; ++a)
            if (T[t].D[a] == T[o].D[tr] && Prod(T[t].D, a + 1, ri) == inner && Prod(T[t].D, 0, a) == 1)
              ai = a;
          if (ok && ai >= 0) need[ai] = No[tr];
        }
        Merge(t, need);
        if (op.nin > 1) MergeFull(op.in[1]);
        break;
      }
      case BuiltinOperator_MEAN: {
        const int t = op.in[0];
        const auto* rp = static_cast<const TfLiteReducerParams*>(g_nodes[i].node.builtin_data);
        const int32_t* ax = ConstI32(op.in[1]);
        const int nax = (int)Prod(T[op.in[1]].D, 0, T[op.in[1]].rank);
        if (!rp || !rp->keep_dims || !ax || T[t].rank != ro) { MergeFull(t); MergeFull(op.in[1]); break; }
        memcpy(need, No, sizeof(need));
        for (int k = 0; k < nax; ++k) {
          const int a = ax[k] < 0 ? ax[k] + ro : ax[k];
          if (a >= 0 && a < ro) need[a] = T[t].D[a];
        }
        Merge(t, need);
        MergeFull(op.in[1]);
        break;
      }
      case BuiltinOperator_STRIDED_SLICE: {
        const int t = op.in[0];
        const auto* sp = static_cast<const TfLiteStridedSliceParams*>(g_nodes[i].node.builtin_data);
        const int32_t* be = ConstI32(op.in[1]);
        const int32_t* en = ConstI32(op.in[2]);
        const int32_t* st = op.nin > 3 ? ConstI32(op.in[3]) : nullptr;
        const int ri = T[t].rank;
        bool ok = en_b && sp && be && en && sp->ellipsis_mask == 0 && sp->new_axis_mask == 0 &&
                  (int)Prod(T[op.in[2]].D, 0, T[op.in[2]].rank) == ri;
        for (int a = 0; ok && a < ri; ++a) {
          const int D = T[t].D[a];
          if (st && st[a] != 1) { ok = false; break; }
          int b0 = (sp->begin_mask >> a & 1) ? 0 : be[a];
          int e0 = (sp->end_mask >> a & 1) ? D : en[a];
          if (b0 < 0) b0 += D;
          if (e0 < 0) e0 += D;
          if (sp->shrink_axis_mask >> a & 1) e0 = b0 + 1;
          if (e0 > D) e0 = D;
          if (b0 < 0 || e0 < 1) { ok = false; break; }
          need[a] = (int16_t)e0;
        }
        if (ok) Merge(t, need); else MergeFull(t);
        for (int j = 1; j < op.nin; ++j) MergeFull(op.in[j]);
        break;
      }
      default:
        for (int j = 0; j < op.nin; ++j) MergeFull(op.in[j]);
        break;
    }
  }
}

// ---- stored shapes (forward) ----
// [0, v) along every axis, inside an array stored compactly with shape s:
// one contiguous run from offset 0?
bool Contig(const int16_t* v, const int16_t* s, int r) {
  int b = -1;
  for (int a = 0; a < r; ++a) {
    if (v[a] > s[a]) return false;
    if (v[a] < s[a]) b = a;
  }
  for (int a = 0; a < b; ++a)
    if (v[a] != 1) return false;
  return true;
}
bool ViewOK(int t, const int16_t* v) {
  const int r = T[t].rank;
  for (int a = 0; a < r; ++a)
    if ((U[t] >> a & 1) && v[a] != 1) return false;
  return Contig(v, S[t], r);
}
void SetView(Dims& d, const int16_t* v, int r) {
  d.size = r;
  for (int a = 0; a < r; ++a) d.data[a] = v[a];
}

bool Forward() {
  const tflite::SubGraph* sg = g_m->subgraphs()->Get(0);
  for (int t = 0; t < g_nt; ++t) {
    memcpy(S[t], T[t].D, sizeof(S[t]));
    U[t] = 0;
  }
  int16_t so[kR], v[kR];
  for (int i = 0; i < g_nops; ++i) {
    const OInfo& op = O[i];
    const int o = op.out, ro = T[o].rank;
    has_view[i] = 0;
    skipv[i] = 0;
    if (i < g_fin_at) continue;      // already ran on full shapes
    if (dead[i]) {
      if (!op.wrapped) return false;  // cannot skip it
      continue;
    }
    // inputs produced by a skipped op are only allowed as A's ignored input
    for (int j = 0; j < op.nin; ++j) {
      const int t = op.in[j];
      if (t < 0 || T[t].producer < 0) continue;
      if (dead[T[t].producer] && !(cmul[i] && !T[t].is_const)) return false;
    }
    if (!op.wrapped) {   // runs on full shapes and reads full layouts
      for (int j = 0; j < op.nin; ++j) {
        const int t = op.in[j];
        if (t >= 0 && (U[t] || !Contig(N[t], S[t], T[t].rank) || !Contig(S[t], T[t].D, T[t].rank)))
          return false;
      }
      continue;
    }
    const int16_t* No = N[o];
    uint8_t uo = 0;
    memcpy(so, No, sizeof(so));
    switch (op.code) {
      case BuiltinOperator_ADD: case BuiltinOperator_SUB: case BuiltinOperator_MUL:
      case BuiltinOperator_SQUARED_DIFFERENCE: case BuiltinOperator_RSQRT: {
        if (cmul[i]) {
          for (int a = 0; a < ro; ++a) {
            so[a] = 1;
            if (T[o].D[a] > 1) uo |= 1 << a;
          }
        } else {
          for (int a = 0; a < ro; ++a) {
            bool all_u = true, any = false;
            for (int j = 0; j < op.nin; ++j) {
              const int t = op.in[j], ri = T[t].rank, ai = a - (ro - ri);
              if (ai < 0 || T[t].D[ai] == 1) continue;
              any = true;
              if (!(U[t] >> ai & 1)) all_u = false;
            }
            if (any && all_u && T[o].D[a] > 1) { so[a] = 1; uo |= 1 << a; }
          }
        }
        for (int j = 0; j < op.nin; ++j) {
          const int t = op.in[j], ri = T[t].rank;
          for (int ai = 0; ai < ri; ++ai) {
            const int a = ai + (ro - ri);
            v[ai] = (T[t].D[ai] == 1 || (U[t] >> ai & 1) || cmul[i]) ? 1 : so[a];
          }
          if (cmul[i] && !T[t].is_const) skipv[i] |= 1 << j;
          else if (T[t].is_const) { if (!Contig(v, T[t].D, ri)) return false; }
          else if (!ViewOK(t, v)) return false;
          if (cmul[i] && T[t].is_const) memcpy(v, T[t].D, sizeof(int16_t) * ri);
          SetView(V[i][j], v, ri);
        }
        break;
      }
      case BuiltinOperator_FULLY_CONNECTED: {
        const int t = op.in[0], ri = T[t].rank;
        if (ri < ro) return false;
        for (int a = 0; a < ro - 1; ++a) {
          const int ai = a + (ri - 1) - (ro - 1);
          if (U[t] >> ai & 1) { so[a] = 1; uo |= 1 << a; }
        }
        so[ro - 1] = T[o].D[ro - 1];
        for (int ai = 0; ai < ri - 1; ++ai) {
          const int a = ai - (ri - 1) + (ro - 1);
          v[ai] = a >= 0 ? so[a] : 1;
        }
        v[ri - 1] = T[t].D[ri - 1];
        if (!ViewOK(t, v)) return false;
        SetView(V[i][0], v, ri);
        for (int j = 1; j < op.nin; ++j)
          if (op.in[j] >= 0) SetView(V[i][j], T[op.in[j]].D, T[op.in[j]].rank);
        break;
      }
      case BuiltinOperator_BATCH_MATMUL: {
        const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[i].node.builtin_data);
        const int tl = op.in[0], tr = op.in[1];
        const int rl = T[tl].rank, rr = T[tr].rank;
        const int lm = bp->adj_x ? rl - 1 : rl - 2, lk = bp->adj_x ? rl - 2 : rl - 1;
        const int rn = bp->adj_y ? rr - 2 : rr - 1, rk = bp->adj_y ? rr - 1 : rr - 2;
        if ((U[tl] >> lk & 1) || (U[tr] >> rk & 1)) return false;
        for (int a = 0; a < ro - 2; ++a) {
          bool all_u = true, any = false;
          const int al = a - (ro - rl), ar = a - (ro - rr);
          if (al >= 0 && T[tl].D[al] > 1) { any = true; if (!(U[tl] >> al & 1)) all_u = false; }
          if (ar >= 0 && T[tr].D[ar] > 1) { any = true; if (!(U[tr] >> ar & 1)) all_u = false; }
          if (any && all_u && T[o].D[a] > 1) { so[a] = 1; uo |= 1 << a; }
        }
        if (U[tl] >> lm & 1) { so[ro - 2] = 1; uo |= 1 << (ro - 2); }
        if (U[tr] >> rn & 1) { so[ro - 1] = 1; uo |= 1 << (ro - 1); }
        const int kv = (kcut[i] && kcut[i] < T[tl].D[lk]) ? kcut[i] : T[tl].D[lk];
        for (int side = 0; side < 2; ++side) {
          const int t = side ? tr : tl, r = side ? rr : rl;
          for (int a = 0; a < r - 2; ++a)
            v[a] = (T[t].D[a] == 1 || (U[t] >> a & 1)) ? 1 : so[a + ro - r];
          if (side == 0) { v[lm] = so[ro - 2]; v[lk] = kv; }
          else { v[rn] = so[ro - 1]; v[rk] = kv; }
          if (!ViewOK(t, v)) return false;
          SetView(V[i][side], v, r);
        }
        break;
      }
      case BuiltinOperator_SOFTMAX: {
        const int t = op.in[0];
        if (U[t] >> (ro - 1) & 1) return false;
        for (int a = 0; a < ro - 1; ++a)
          if (U[t] >> a & 1) { so[a] = 1; uo |= 1 << a; }
        if (!ViewOK(t, so)) return false;
        SetView(V[i][0], so, ro);
        break;
      }
      case BuiltinOperator_TRANSPOSE: {
        const int t = op.in[0];
        const int32_t* perm = ConstI32(op.in[1]);
        if (!perm) return false;
        for (int k = 0; k < ro; ++k) {
          if (U[t] >> perm[k] & 1) { so[k] = 1; uo |= 1 << k; }
          v[perm[k]] = so[k];
        }
        if (!ViewOK(t, v)) return false;
        SetView(V[i][0], v, ro);
        SetView(V[i][1], T[op.in[1]].D, T[op.in[1]].rank);
        break;
      }
      case BuiltinOperator_RESHAPE: {
        const int t = op.in[0], ri = T[t].rank;
        int ar = -1;
        for (int a = 0; a < ri; ++a)
          if (S[t][a] < T[t].D[a]) { if (ar >= 0) return false; ar = a; }
        memcpy(so, T[o].D, sizeof(so));
        if (ar >= 0) {
          if (Prod(T[t].D, 0, ar) != 1) return false;
          const int64_t inner = Prod(T[t].D, ar + 1, ri);
          int tt = -1;
          for (int a = 0; a < ro; ++a)
            if (T[o].D[a] == T[t].D[ar] && Prod(T[o].D, a + 1, ro) == inner && Prod(T[o].D, 0, a) == 1)
              tt = a;
          if (tt < 0) return false;
          so[tt] = S[t][ar];
          if (U[t] >> ar & 1) uo |= 1 << tt;
          if (so[tt] < No[tt] && !(uo >> tt & 1)) return false;
        }
        SetView(V[i][0], S[t], ri);
        if (op.nin > 1 && op.in[1] >= 0) SetView(V[i][1], T[op.in[1]].D, T[op.in[1]].rank);
        break;
      }
      case BuiltinOperator_MEAN: {
        const int t = op.in[0];
        const int32_t* ax = ConstI32(op.in[1]);
        if (!ax || T[t].rank != ro) return false;
        const int nax = (int)Prod(T[op.in[1]].D, 0, T[op.in[1]].rank);
        uint8_t red = 0;
        for (int k = 0; k < nax; ++k) red |= 1 << (ax[k] < 0 ? ax[k] + ro : ax[k]);
        for (int a = 0; a < ro; ++a) {
          if (red >> a & 1) {
            if (U[t] >> a & 1) return false;
            so[a] = 1;
            v[a] = T[t].D[a];
          } else {
            if (U[t] >> a & 1) { so[a] = 1; uo |= 1 << a; }
            v[a] = so[a];
          }
        }
        if (!ViewOK(t, v)) return false;
        SetView(V[i][0], v, ro);
        SetView(V[i][1], T[op.in[1]].D, T[op.in[1]].rank);
        break;
      }
      default:
        return false;
    }
    // two slots on one tensor must see the same view
    for (int j = 0; j < op.nin; ++j)
      for (int k = j + 1; k < op.nin; ++k)
        if (op.in[j] >= 0 && op.in[j] == op.in[k] &&
            memcmp(&V[i][j], &V[i][k], sizeof(Dims)) != 0) return false;
    memcpy(S[o], so, sizeof(so));
    U[o] = uo;
    SetView(V[i][kSlots], so, ro);
    has_view[i] = 1;
  }
  for (unsigned k = 0; k < sg->outputs()->size(); ++k) {
    const int t = sg->outputs()->Get(k);
    if (U[t] || memcmp(S[t], T[t].D, sizeof(int16_t) * T[t].rank) != 0) return false;
  }
  return true;
}

// C: the number of keys L that attention may be cut to, from the int8 mask
// actually computed for this input (g_seq: no cut). Only the C bit uses it.
int ComputeL() {
  int L = g_seq;
  if (g_nblk > 0) {
    int mt = -1;
    bool ok = true;
    for (int k = 0; k < g_nblk; ++k) {
      if (Bk[k].mask_t < 0 || (mt >= 0 && Bk[k].mask_t != mt)) ok = false;
      mt = Bk[k].mask_t;
    }
    if (ok && mt >= 0 && T[mt].D[T[mt].rank - 1] == g_seq) {
      const int8_t* m = static_cast<const int8_t*>(g_evals[mt].data.data);
      int l = 1;
      while (l < g_seq && m[l] == m[0]) ++l;
      bool rest = true;
      for (int k = l + 1; k < g_seq; ++k)
        if (m[k] != m[l]) rest = false;
#if defined(HOST_SIM) && BERTPLAN_TRACE
      fprintf(stderr, "mask t=%d prod=%d fin=%d fin_at=%d m0=%d m11=%d m12=%d m124=%d l=%d rest=%d nblk=%d inf=%d\n", mt, T[mt].producer, g_fin, g_fin_at, m[0], m[11], m[12], m[124], l, (int)rest, g_nblk, g_stats.inferences);
#endif
      if (l < g_seq && rest) {
        bool all = true;
        for (int k = 0; k < g_nblk; ++k)
          if (!ProveC(Bk[k], m[0], m[l])) all = false;
        if (all) L = l;
      }
    }
  }
  return L;
}

// Build the plan for flags (bit 0 A, 1 B, 2 C) with attention cut to L keys.
// Reads only the graph, shapes, constants and quantization parameters: no
// tensor values, so it also runs in Prepare (L == g_seq there).
bool BuildL(unsigned flags, int L) {
  memset(kcut, 0, sizeof(kcut[0]) * g_nops);
  memset(cmul, 0, sizeof(cmul[0]) * g_nops);
  for (int k = 0; k < g_nblk; ++k) {
    if (L < g_seq && Bk[k].pv >= 0) kcut[Bk[k].pv] = (int16_t)L;
    if ((flags & 1) && Bk[k].n > 0 && Bk[k].const_first) cmul[Bk[k].chain[0]] = 1;
  }
  Backward(flags & 2);
  if (!Forward()) return false;
  g_stats.last_L = L;
  return true;
}

// Everything Build() depends on that can change between inferences: the
// enable bits, where the plan starts, and the int8 mask values (Build only
// uses the mask through these: run length of m[0], the value after it, and
// whether the rest is all that value).
struct PlanKey {
  unsigned enable;
  int fin_at, l, m0, ml, rest;
};
PlanKey MakeKey() {
  PlanKey k = {g_enable, g_fin_at, 0, 0, 0, 0};
  for (int b = 0; b < g_nblk; ++b) {
    const int mt = Bk[b].mask_t;
    if (mt < 0) continue;
    const int8_t* m = static_cast<const int8_t*>(g_evals[mt].data.data);
    const int n = T[mt].D[T[mt].rank - 1];
    int l = 1;
    while (l < n && m[l] == m[0]) ++l;
    int rest = 1;
    for (int i = l + 1; i < n; ++i)
      if (m[i] != m[l]) rest = 0;
    k.l = l;
    k.m0 = m[0];
    k.ml = l < n ? m[l] : 0;
    k.rest = rest;
    break;
  }
  return k;
}
PlanKey g_key;
bool g_key_valid;

// The plan for "no C cut" (L == g_seq), built once in Prepare (see
// PrepareInit). It is what Finalize would build whenever ComputeL() gives
// g_seq, for the same enable bits and fin_at; on the board that is every
// inference (the int8 mask of this model is one value everywhere).
bool g_pre_ok;          // the precomputed plan exists
bool g_hold_pre;        // the plan arrays currently hold it
unsigned g_pre_enable;
int g_pre_fin_at = -1;
int g_pre_L, g_pre_flags, g_pre_nd, g_pre_nr;

// The old Finalize loop: first of 7, 6, 2, 0 (masked by g_enable) that plans.
// Lc is the C cut for this input; tries without the C bit use g_seq, exactly
// as Build() did when it computed L itself.
void RunTries(int Lc) {
  const unsigned tries[4] = {7u & g_enable, 6u & g_enable, 2u & g_enable, 0u};
  for (int k = 0; k < 4; ++k) {
    if (k > 0 && tries[k] == tries[k - 1]) continue;
    if (BuildL(tries[k], (tries[k] & 4) ? Lc : g_seq)) {
      g_stats.last_flags = (int)tries[k];
      int nd = 0, nr = 0;
      for (int i = g_fin_at; i < g_nops; ++i) {
        if (dead[i]) ++nd;
        else if (has_view[i]) {
          for (int a = 0; a < T[O[i].out].rank; ++a)
            if (V[i][kSlots].data[a] != T[O[i].out].D[a]) { ++nr; break; }
        }
      }
      g_stats.ops_dead = nd;
      g_stats.ops_reduced = nr;
      return;
    }
  }
  g_stats.last_flags = -1;
}
bool PreMatches() {
  return g_pre_ok && g_pre_enable == g_enable && g_pre_fin_at == g_fin_at;
}
void SavePre() {
  g_pre_L = g_stats.last_L;
  g_pre_flags = g_stats.last_flags;
  g_pre_nd = g_stats.ops_dead;
  g_pre_nr = g_stats.ops_reduced;
}

void Finalize() {
  g_active = false;
  if (!NPU_BERT_PLAN || !g_static_ok) return;
  // Same inputs as last time: the plan in the arrays is still the right one.
  const PlanKey key = MakeKey();
  if (g_key_valid && key.enable == g_key.enable && key.fin_at == g_key.fin_at && key.l == g_key.l &&
      key.m0 == g_key.m0 && key.ml == g_key.ml && key.rest == g_key.rest) {
    g_active = g_stats.last_flags >= 0;
    return;
  }
  g_key = key;
  g_key_valid = true;
  const int Lc = (g_enable & 4) ? ComputeL() : g_seq;
  if (Lc == g_seq && PreMatches() && g_hold_pre) {
    // the arrays already hold the plan built in Prepare
    g_stats.last_L = g_pre_L;
    g_stats.last_flags = g_pre_flags;
    g_stats.ops_dead = g_pre_nd;
    g_stats.ops_reduced = g_pre_nr;
    g_active = g_stats.last_flags >= 0;
    return;
  }
  RunTries(Lc);
  g_hold_pre = Lc == g_seq && PreMatches();
  if (g_hold_pre) SavePre();
  g_active = g_stats.last_flags >= 0;
}

// Called at the start of every wrapped Eval. Returns the op index if the plan
// applies to this op, else -1.
int Enter(TfLiteContext* ctx, TfLiteNode* node) {
  if (!NPU_BERT_PLAN) return -1;
  ++g_stats.entered;
  if (!g_static_done) {
    g_static_done = true;
    g_static_ok = StaticInit(ctx);
  }
  if (!g_static_ok) return -1;
  tflite::MicroGraph& graph = tflite::GetMicroContext(ctx)->graph();
  if (graph.GetCurrentSubgraphIndex() != 0) return -1;
  const tflite::NodeAndRegistration* nr = reinterpret_cast<const tflite::NodeAndRegistration*>(node);
  const int i = (int)(nr - g_nodes);
  if (i < 0 || i >= g_nops || &g_nodes[i].node != node) return -1;
  if (i <= g_last_idx) {   // a new inference
    g_finalized = false;
    g_active = false;
    npu_hw::xmem_invalidate();
  }
  g_last_idx = i;
  if (!g_finalized && i > g_fin) {
    g_finalized = true;
    g_fin_at = i;
    ++g_stats.inferences;
    Finalize();
  }
  return (g_active && i >= g_fin_at) ? i : -1;
}


// ---- residual ADD + LayerNorm on the NPU (NPU_LN_FUSE, fastops::LnChain) ----
// op a: residual ADD -> x; a+1 MEAN(x) -> mean; a+2 SQUARED_DIFFERENCE(x, mean);
// a+3 MEAN; a+4 ADD(eps); a+5 RSQRT -> rs; a+6 MUL(rs, gamma) -> g;
// a+7 MUL(x, g) -> xm; a+8 MUL(mean, g) -> mm; a+9 SUB(beta, mm) -> bb;
// a+10 ADD(xm, bb). Nothing else reads the tensors between a and a+10, so op a
// computes a+10's output directly and a+1..a+10 are skipped.
constexpr int kMaxLn = 32;
struct LnPre {   // everything about a chain that does not depend on the input
  tflite::ArithmeticParams add0, sq, g, xm, mm, sb, add;
  int8_t rs_of[256];
  fastops::LnChainArgs args;
};
LnPre g_lnp[kMaxLn];
int g_nln;
int8_t g_ln_ok[kMaxOps];   // op a: 0 not checked, k > 0: chain g_lnp[k - 1], -1 no chain
int g_ln_a = -1, g_ln_inf = -1;
#if FASTOPS_VERIFY
alignas(4) int8_t g_ln_out[65536];   // host check: the chain's result, compared at a+10
#endif

bool Reads(int k, int t) {
  for (int j = 0; j < O[k].nin; ++j)
    if (O[k].in[j] == t) return true;
  return false;
}
// every op reading t is one of r[0..n-1]
bool OnlyReaders(int t, const int* r, int n) {
  if (g_last[t] < 0 || g_last[t] >= g_nops) return false;
  for (int k = T[t].producer + 1; k <= g_last[t]; ++k) {
    if (!Reads(k, t)) continue;
    bool ok = false;
    for (int j = 0; j < n; ++j) ok |= (k == r[j]);
    if (!ok) return false;
  }
  return true;
}
tflite::ArithmeticParams MulParams(int k) {
  const tflite::OpDataMul* d = static_cast<const tflite::OpDataMul*>(g_nodes[k].node.user_data);
  tflite::ArithmeticParams p;
  p.input1_offset = -d->input1_zero_point;
  p.input2_offset = -d->input2_zero_point;
  p.output_offset = d->output_zero_point;
  p.output_multiplier = d->output_multiplier;
  p.output_shift = d->output_shift;
  p.quantized_activation_min = d->output_activation_min;
  p.quantized_activation_max = d->output_activation_max;
  return p;
}
template <typename D>
tflite::ArithmeticParams AddSubParams(int k) {
  const D* d = static_cast<const D*>(g_nodes[k].node.user_data);
  tflite::ArithmeticParams p;
  p.left_shift = d->left_shift;
  p.input1_offset = d->input1_offset;
  p.input1_multiplier = d->input1_multiplier;
  p.input1_shift = d->input1_shift;
  p.input2_offset = d->input2_offset;
  p.input2_multiplier = d->input2_multiplier;
  p.input2_shift = d->input2_shift;
  p.output_offset = d->output_offset;
  p.output_multiplier = d->output_multiplier;
  p.output_shift = d->output_shift;
  p.quantized_activation_min = d->output_activation_min;
  p.quantized_activation_max = d->output_activation_max;
  return p;
}
int64_t Numel(int i, int slot) {   // elements op i sees at input / output slot (its view)
  const int t = slot < kSlots ? O[i].in[slot] : O[i].out;
  int64_t n = 1;
  if (has_view[i]) {
    for (int a = 0; a < V[i][slot].size; ++a) n *= V[i][slot].data[a];
  } else {
    for (int a = 0; a < T[t].rank; ++a) n *= T[t].D[a];
  }
  return n;
}
// squared_difference.cc's OpData (tflm_patches): same layout
struct SqDiffOpData {
  bool requires_broadcast;
  tflite::ArithmeticParams arithmetic_params;
};
// elementwise.cc's OpDataAbsRsqrt (tflm_patches): same layout
struct RsqrtOpData {
  int32_t multiplier;
  int shift;
  int input_offset;
  int output_offset;
  bool needs_rescale;
  TfLiteQuantizationType input_quantization_type;
  TfLiteType input_type;
  bool lut_ok;
  int8_t lut[256];
};
// The thresholds of MEAN op k over n values (as PrepareTables), or nullptr.
const fastops::MeanTable* MeanTableOf(int k, int n) {
  const auto* d = static_cast<const tflite::OpDataReduce*>(g_nodes[k].node.user_data);
  if (d->input_zp == d->output_zp && d->input_scale == d->output_scale) return nullptr;
  const float scale = d->input_scale / d->output_scale;
  const float bias = -d->input_zp * scale;
  return fastops::FindMean(scale, bias, d->output_zp, n);
}
bool LnStatic(int a) {
  if (a + 10 >= g_nops) return false;
  const int code[11] = {BuiltinOperator_ADD, BuiltinOperator_MEAN, BuiltinOperator_SQUARED_DIFFERENCE,
                        BuiltinOperator_MEAN, BuiltinOperator_ADD, BuiltinOperator_RSQRT,
                        BuiltinOperator_MUL, BuiltinOperator_MUL, BuiltinOperator_MUL,
                        BuiltinOperator_SUB, BuiltinOperator_ADD};
  for (int k = 0; k <= 10; ++k)
    if (O[a + k].code != code[k] || !O[a + k].wrapped || !T[O[a + k].out].int8) return false;
  const int x = O[a].out, mean = O[a + 1].out, sq = O[a + 2].out, rs = O[a + 5].out;
  const int g = O[a + 6].out, xm = O[a + 7].out, mm = O[a + 8].out, bb = O[a + 9].out;
  if (O[a + 1].in[0] != x || O[a + 3].in[0] != sq || O[a + 5].in[0] != O[a + 4].out) return false;
  if (O[a + 2].nin != 2 || !Reads(a + 2, x) || !Reads(a + 2, mean)) return false;
  if (O[a + 4].nin != 2 || (O[a + 4].in[0] != O[a + 3].out && O[a + 4].in[1] != O[a + 3].out)) return false;
  if (O[a + 6].in[0] != rs || !T[O[a + 6].in[1]].is_const) return false;
  if (O[a + 7].in[0] != x || O[a + 7].in[1] != g) return false;
  if (O[a + 8].in[0] != mean || O[a + 8].in[1] != g) return false;
  if (!T[O[a + 9].in[0]].is_const || O[a + 9].in[1] != mm) return false;
  if (O[a + 10].in[0] != xm || O[a + 10].in[1] != bb) return false;
  const int rx[3] = {a + 1, a + 2, a + 7}, rm[2] = {a + 2, a + 8}, rq[1] = {a + 3};
  const int rg[2] = {a + 7, a + 8}, ro[1] = {a + 10}, rb[1] = {a + 9};
  const int r4[1] = {a + 4}, r5[1] = {a + 5}, r6[1] = {a + 6};
  if (!OnlyReaders(O[a + 3].out, r4, 1) || !OnlyReaders(O[a + 4].out, r5, 1) ||
      !OnlyReaders(rs, r6, 1))
    return false;
  if (!OnlyReaders(x, rx, 3) || !OnlyReaders(mean, rm, 2) || !OnlyReaders(sq, rq, 1) ||
      !OnlyReaders(g, rg, 2) || !OnlyReaders(xm, ro, 1) || !OnlyReaders(mm, rb, 1) ||
      !OnlyReaders(bb, ro, 1))
    return false;
  const int C = T[x].D[T[x].rank - 1];
  const int tg = O[a + 6].in[1], tb = O[a + 9].in[0];
  if (T[tg].rank != 1 || T[tg].D[0] != C || T[tb].rank != 1 || T[tb].D[0] != C) return false;
  if (!T[tg].int8 || !T[tb].int8 || !T[rs].int8 || !T[mean].int8) return false;
  for (int k = 0; k <= 10; ++k)
    if (!g_nodes[a + k].node.user_data) return false;
  return true;
}
// Collect the chain at op a: parameters and tables, all model constants.
bool LnBuild(int a, LnPre* b) {
  if (!LnStatic(a)) return false;
  b->add0 = AddSubParams<tflite::OpDataAdd>(a);
  b->sq = static_cast<const SqDiffOpData*>(g_nodes[a + 2].node.user_data)->arithmetic_params;
  b->g = MulParams(a + 6);
  b->xm = MulParams(a + 7);
  b->mm = MulParams(a + 8);
  b->sb = AddSubParams<tflite::OpDataSub>(a + 9);
  b->add = AddSubParams<tflite::OpDataAdd>(a + 10);
  fastops::LnChainArgs& r = b->args;
  r.add0 = &b->add0;  r.sq = &b->sq;  r.g = &b->g;  r.xm = &b->xm;  r.mm = &b->mm;
  r.sb = &b->sb;  r.add = &b->add;
  r.t_add0 = fastops::PreparedScaled(a, b->add0);
  r.t_sq = fastops::PreparedScaled(a + 2, b->sq);
  r.t_sb = fastops::PreparedScaled(a + 9, b->sb);
  r.t_add = fastops::PreparedScaled(a + 10, b->add);
  if (!r.t_add0 || !r.t_sq || !r.t_sb || !r.t_add) return false;
  const int x = O[a].out;
  r.C = T[x].D[T[x].rank - 1];
  r.x_first = O[a + 2].in[0] == x;
  r.m1 = MeanTableOf(a + 1, r.C);
  r.m2 = MeanTableOf(a + 3, r.C);
  if (!r.m1 || !r.m2) return false;
  // MEAN(d) -> ADD(eps) -> RSQRT as one table. ADD is monotone, so the inputs
  // RSQRT rejects (below its zero point) are those with MEAN(d) < rs_min.
  const auto* rq = static_cast<const RsqrtOpData*>(g_nodes[a + 5].node.user_data);
  const int xs = O[a + 4].in[0] == O[a + 3].out ? 0 : 1;
  bool sc = true;
  const int8_t eps = ConstScalarI8(O[a + 4].in[1 - xs], &sc);
  if (!sc || !rq->lut_ok) return false;
  r.rs_min = 128;
  for (int q = 127; q >= -128; --q) {
    const int8_t v = EvalBin(a + 4, xs, (int8_t)q, eps);
    b->rs_of[q + 128] = rq->lut[v + 128];
    if (v >= rq->input_offset) r.rs_min = q;
  }
  r.rs_of = b->rs_of;
  return true;
}
LnPre* LnAt(int a) {
  if (g_ln_ok[a] == 0) {
    g_ln_ok[a] = -1;
    if (g_nln < kMaxLn && LnBuild(a, &g_lnp[g_nln])) g_ln_ok[a] = (int8_t)++g_nln;
  }
  return g_ln_ok[a] > 0 ? &g_lnp[g_ln_ok[a] - 1] : nullptr;
}
int LastDim(int i, int slot) {   // of op i's input, as the op sees it
  const int t = O[i].in[slot];
  if (has_view[i]) return V[i][slot].size > 0 ? V[i][slot].data[V[i][slot].size - 1] : 1;
  return T[t].rank > 0 ? T[t].D[T[t].rank - 1] : 1;
}
// Can the chain at a run on the NPU in this inference? Fills in its operands.
fastops::LnChainArgs* LnStart(int a) {
  if (!NPU_LN_FUSE || a < g_fin_at) return nullptr;
  LnPre* p = LnAt(a);
  if (!p) return nullptr;
  for (int k = 0; k <= 10; ++k)
    if (dead[a + k] || cmul[a + k] || skipv[a + k]) return nullptr;
  fastops::LnChainArgs& r = p->args;
  const int64_t n = Numel(a, kSlots);
  if (n % r.C != 0) return nullptr;
  r.rows = (int)(n / r.C);
  // every op of the chain sees the same rows (the MEANs: row sums of n / C)
  if (Numel(a + 2, kSlots) != n ||
      Numel(a + 10, kSlots) != n || Numel(a + 1, kSlots) != r.rows ||
      Numel(a + 3, kSlots) != r.rows || Numel(a + 5, kSlots) != r.rows || Numel(a + 3, 0) != n)
    return nullptr;
  // the ADD's operands: all rows, or (at most one of them) one row for all
  const int sb = Numel(a, 1) == n ? 1 : 0, sa = 1 - sb;
  const int64_t na = Numel(a, sa);
  if (Numel(a, sb) != n || (na != n && (na != r.C || LastDim(a, sa) != r.C))) return nullptr;
  r.a = static_cast<const int8_t*>(g_evals[O[a].in[sa]].data.data);
  r.b = static_cast<const int8_t*>(g_evals[O[a].in[sb]].data.data);
  r.na = (int)na;
  r.ta = sa == 0 ? r.t_add0->t1 : r.t_add0->t2;
  r.tb = sa == 0 ? r.t_add0->t2 : r.t_add0->t1;
  r.gamma = static_cast<const int8_t*>(g_evals[O[a + 6].in[1]].data.data);
  r.beta = static_cast<const int8_t*>(g_evals[O[a + 9].in[0]].data.data);
  r.out = static_cast<int8_t*>(g_evals[O[a + 10].out].data.data);
  return fastops::LnChainOk(r) ? &r : nullptr;
}

// The 256-entry table of block b's chain (Q*K^T value -> SOFTMAX input) when
// every mask element is mv. false: some operand is not a constant scalar.
bool BuildChainLut(Blk& b, int8_t mv) {
  if (b.lut_valid && b.lut_mv == mv) return true;
  int8_t y[4];
  for (int c = 0; c < b.n; ++c) {
    const int ot = O[b.chain[c]].in[1 - b.xslot[c]];
    bool sc = true;
    y[c] = ot == b.mask_t ? mv : ConstScalarI8(ot, &sc);
    if (!sc) return false;
  }
  for (int x = -128; x <= 127; ++x) {
    int8_t v = (int8_t)x;
    for (int c = 0; c < b.n; ++c) v = EvalBin(b.chain[c], b.xslot[c], v, y[c]);
    b.lut[x + 128] = (uint8_t)v;
  }
  b.lut_mv = mv;
  b.lut_valid = true;
  return true;
}

// Tensors whose lifetime overlaps [FC op i .. TRANSPOSE i + 2] (graph facts
// only, collected in Prepare); DstFree then only compares addresses.
constexpr int kMaxLive = 4096;
int16_t g_live[kMaxLive];
int16_t g_live_at[kMaxOps], g_live_n[kMaxOps];   // g_live_at[i] < 0: not collected
int g_live_used;

// Work that only depends on the model, moved out of the first inference.
void PrepareFusions() {
  for (int a = 0; a < g_nops; ++a)
    if (O[a].code == BuiltinOperator_ADD) LnAt(a);
  for (int k = 0; k < g_nblk; ++k) {
    Blk& b = Bk[k];
    if (b.n <= 0 || b.const_first || b.mask_t < 0) continue;
    // Table for "nothing masked": the mask then adds 0.0, i.e. its zero point.
    // Any other mask value rebuilds the table at run time (BmmFusesChain).
    const auto* tensors = g_m->subgraphs()->Get(0)->tensors();
    const auto* q = tensors->Get(b.mask_t)->quantization();
    if (q && q->zero_point() && q->zero_point()->size() == 1)
      BuildChainLut(b, (int8_t)q->zero_point()->Get(0));
  }
  g_live_used = 0;
  for (int i = 0; i < g_nops; ++i) {
    g_live_at[i] = -1;
    if (i + 2 >= g_nops || O[i].code != BuiltinOperator_FULLY_CONNECTED ||
        O[i + 1].code != BuiltinOperator_RESHAPE || O[i + 2].code != BuiltinOperator_TRANSPOSE)
      continue;
    const int at = g_live_used;
    bool fits = true;
    for (int u = 0; u < g_nt && fits; ++u) {
      if (u == O[i].out || u == O[i + 1].out || u == O[i + 2].out || T[u].is_const) continue;
      const int last = g_last[u] > T[u].producer ? g_last[u] : T[u].producer;
      if (last >= 0 && last < i) continue;
      if (T[u].producer > i + 2) continue;
      if (g_live_used >= kMaxLive) fits = false;
      else g_live[g_live_used++] = (int16_t)u;
    }
    if (!fits) { g_live_used = at; continue; }
    g_live_at[i] = (int16_t)at;
    g_live_n[i] = (int16_t)(g_live_used - at);
  }
}

// ---- kernel wrappers ----
constexpr int kNumWrapped = 11;
const BuiltinOperator kWrappedOps[kNumWrapped] = {
    BuiltinOperator_ADD, BuiltinOperator_SUB, BuiltinOperator_MUL,
    BuiltinOperator_SQUARED_DIFFERENCE, BuiltinOperator_RSQRT, BuiltinOperator_MEAN,
    BuiltinOperator_SOFTMAX, BuiltinOperator_FULLY_CONNECTED, BuiltinOperator_BATCH_MATMUL,
    BuiltinOperator_TRANSPOSE, BuiltinOperator_RESHAPE};
TfLiteStatus (*g_orig[kNumWrapped])(TfLiteContext*, TfLiteNode*);
TfLiteStatus (*g_orig_prep[kNumWrapped])(TfLiteContext*, TfLiteNode*);

template <int K>
TfLiteStatus RunOp(int i, TfLiteContext* ctx, TfLiteNode* node);

template <int K>
TfLiteStatus RunOp(int i, TfLiteContext* ctx, TfLiteNode* node);
// The LayerNorm chain's ops (see LnStart). Returns true if op i is done.
template <int K>
bool LnStep(int i, TfLiteContext* ctx, TfLiteNode* node, TfLiteStatus* st) {
  if (g_ln_a >= 0 && g_ln_inf == g_stats.inferences && i > g_ln_a && i <= g_ln_a + 10) {
    *st = kTfLiteOk;
#if FASTOPS_VERIFY
    *st = RunOp<K>(i, ctx, node);   // host check: run the real ops, compare the last output
    if (i == g_ln_a + 10) {
      const fastops::LnChainArgs& r = LnAt(g_ln_a)->args;
      if (memcmp(g_ln_out, g_evals[O[i].out].data.data, (size_t)r.rows * r.C) != 0) {
        fprintf(stderr, "LayerNorm chain mismatch at op %d\n", i);
        abort();
      }
      ++g_stats.ln_checked;
    }
#endif
    if (i == g_ln_a + 10) g_ln_a = -1;
    return true;
  }
  if (O[i].code != BuiltinOperator_ADD) return false;
  fastops::LnChainArgs* r = LnStart(i);
  if (!r) return false;
#if FASTOPS_VERIFY
  r->out = g_ln_out;
#endif
  *st = fastops::LnChain(*r) ? kTfLiteOk : kTfLiteError;
#if FASTOPS_VERIFY
  *st = RunOp<K>(i, ctx, node);
#endif
  g_ln_a = i;
  g_ln_inf = g_stats.inferences;
  ++g_stats.ln_fused;
  return true;
}

template <int K>
TfLiteStatus WrappedImpl(TfLiteContext* ctx, TfLiteNode* node) {
  const int i = Enter(ctx, node);
  if (i >= 0 && (i == g_fuse_r || i == g_fuse_t) && g_fuse_inf == g_stats.inferences) {
    // The FULLY_CONNECTED before this RESHAPE / TRANSPOSE has already written
    // the TRANSPOSE's output (FcWritesTransposed): nothing left to do.
#if FASTOPS_VERIFY
    // host check: the FC also wrote its normal output, so run both ops for
    // real and compare the TRANSPOSE's result with what the FC wrote
    if (i == g_fuse_r) return RunOp<K>(i, ctx, node);
    g_fuse_inf = -1;
    const int t3 = O[i].out;
    int8_t* d = static_cast<int8_t*>(g_evals[t3].data.data);
    const size_t n = g_fuse_n;   // what the FC wrote (the TRANSPOSE's view)
    const TfLiteStatus s = RunOp<K>(i, ctx, node);
    if (n > sizeof(g_fuse_keep) || memcmp(g_fuse_keep, d, n) != 0) {
      fprintf(stderr, "FC -> TRANSPOSE fusion mismatch at op %d\n", i);
      abort();
    }
    ++g_stats.fc_tr_checked;
    return s;
#else
    if (i == g_fuse_t) g_fuse_inf = -1;
    return kTfLiteOk;
#endif
  }
  if (i >= 0 && i == g_f2_t && g_f2_inf == g_stats.inferences) {
    // The BATCH_MATMUL before has written this TRANSPOSE's result into its own
    // output buffer: the TRANSPOSE is just a copy of it, left to the next op.
    g_f2_inf = -1;
    // every head was written fused (they all have the same shape, so they all
    // take the same path); anything else would leave a mixed layout
    if (g_f2_heads != g_f2_h) abort();
    const int8_t* src = static_cast<const int8_t*>(g_evals[O[i].in[0]].data.data);
    int8_t* dst = static_cast<int8_t*>(g_evals[O[i].out].data.data);
    TfLiteStatus s = kTfLiteOk;
#if FASTOPS_VERIFY
    // host check: the tensor holds the normal layout; run the TRANSPOSE for
    // real and compare with the fused layout, then put that into the tensor
    s = RunOp<K>(i, ctx, node);
    if (g_f2_n > sizeof(g_f2_shadow) || memcmp(g_f2_shadow, dst, g_f2_n) != 0) {
      fprintf(stderr, "BMM -> TRANSPOSE fusion mismatch at op %d\n", i);
      abort();
    }
    memcpy(const_cast<int8_t*>(src), g_f2_shadow, g_f2_n);
    ++g_stats.bmm_tr_checked;
#endif
    fastops::LazyFlush();
    fastops::LazyCopy& l = fastops::Lazy();
    l.src = src;
    l.dst = dst;
    l.n = g_f2_n;
    l.pending = true;
    return s;
  }
  if (i >= 0 && g_qkt_inf == g_stats.inferences && g_qkt_heads == g_qkt_h && g_qkt_blk >= 0) {
    const Blk& b = Bk[g_qkt_blk];
    for (int c = 0; c < b.n; ++c) {
      if (b.chain[c] != i) continue;
#if FASTOPS_VERIFY
      const TfLiteStatus s = RunOp<K>(i, ctx, node);
      if (c == b.n - 1) {
        const int8_t* ref = static_cast<const int8_t*>(g_evals[O[i].out].data.data);
        const int rows = g_qkt_h * g_qkt_M;
        const int stride = (g_qkt_N + 3) & ~3;
        for (int r = 0; r < rows; ++r) {
          if (memcmp(ref + (size_t)r * g_qkt_N, g_qkt_pad + (size_t)r * stride, g_qkt_N) != 0) {
            fprintf(stderr, "Q*K^T chain LUT fusion mismatch at op %d row %d\n", i, r);
            abort();
          }
        }
        ++fastops::VerifiedCalls();
      }
      return s;
#else
      return kTfLiteOk;
#endif
    }
  }
  if (i >= 0 && NPU_LN_FUSE) {
    TfLiteStatus st;
    if (LnStep<K>(i, ctx, node, &st)) return st;
  }
  return RunOp<K>(i, ctx, node);
}

size_t Bytes(int t);

template <int K>
TfLiteStatus RunOp(int i, TfLiteContext* ctx, TfLiteNode* node) {
  if (i < 0) return g_orig[K](ctx, node);
  if (dead[i]) return kTfLiteOk;
  if (!has_view[i]) return g_orig[K](ctx, node);
  TfLiteIntArray* saved[kSlots + 1];
  int16_t idx[kSlots + 1];
  const OInfo& op = O[i];
  for (int j = 0; j <= kSlots; ++j) {
    const int t = j < kSlots ? (j < op.nin ? op.in[j] : -1) : op.out;
    idx[j] = (int16_t)t;
    if (t < 0 || (j < kSlots && (skipv[i] >> j & 1))) { idx[j] = -1; continue; }
    saved[j] = g_evals[t].dims;
    g_evals[t].dims = reinterpret_cast<TfLiteIntArray*>(&V[i][j]);
  }
  // A: the ignored input is read at shape [1, ..., 1] (any value gives the result)
  Dims ones;
  for (int j = 0; j < op.nin; ++j) {
    if (!(skipv[i] >> j & 1)) continue;
    const int t = op.in[j];
    ones.size = T[t].rank;
    for (int a = 0; a < ones.size; ++a) ones.data[a] = 1;
    saved[j] = g_evals[t].dims;
    g_evals[t].dims = reinterpret_cast<TfLiteIntArray*>(&ones);
    idx[j] = (int16_t)t;
  }
  const TfLiteStatus s = g_orig[K](ctx, node);
  if (op.out >= 0 && !T[op.out].is_const) {
    npu_hw::XmemCache& xc = npu_hw::xmem_cache();
    if (xc.valid) {
      const uintptr_t xa = reinterpret_cast<uintptr_t>(xc.ptr);
      const uintptr_t xb = xa + (size_t)xc.words * 4;
      const uintptr_t oa = reinterpret_cast<uintptr_t>(g_evals[op.out].data.data);
      const uintptr_t ob = oa + Bytes(op.out);
      if (oa < xb && xa < ob) xc.valid = false;
    }
  }
  for (int j = kSlots; j >= 0; --j)
    if (idx[j] >= 0) g_evals[idx[j]].dims = saved[j];
  return s;
}

// Measurement only (OP_PROFILE=1): cycles per wrapped op kind, printed by op_profiler.
// Index of `node` in subgraph 0 (-1 if it is not there).
int NodeIndex(TfLiteContext* ctx, TfLiteNode* node) {
  tflite::MicroGraph& graph = tflite::GetMicroContext(ctx)->graph();
  if (graph.GetCurrentSubgraphIndex() != 0) return -1;
  const tflite::NodeAndRegistration* nodes = graph.GetAllocations()[0].node_and_registrations;
  const tflite::NodeAndRegistration* nr = reinterpret_cast<const tflite::NodeAndRegistration*>(node);
  const int i = (int)(nr - nodes);
  if (i < 0 || i >= fastops::kMaxNodes || &nodes[i].node != node) return -1;
  return i;
}
int g_cur_node = -1;   // node being evaluated (CurrentNode)

template <int K>
TfLiteStatus Wrapped(TfLiteContext* ctx, TfLiteNode* node) {
  g_cur_node = NodeIndex(ctx, node);
#if defined(OP_PROFILE) && OP_PROFILE
  const uint64_t t0 = perf_get_mcycle64();
  const TfLiteStatus s = WrappedImpl<K>(ctx, node);
  g_op_cyc[K] += perf_get_mcycle64() - t0;
  ++g_op_n[K];
#else
  const TfLiteStatus s = WrappedImpl<K>(ctx, node);
#endif
  g_cur_node = -1;
  return s;
}

// ---- planner set-up in Prepare (outside the timed Invoke) ----
bool IsWrappedInvoke(TfLiteStatus (*f)(TfLiteContext*, TfLiteNode*)) {
  return f == &Wrapped<0> || f == &Wrapped<1> || f == &Wrapped<2> || f == &Wrapped<3> ||
         f == &Wrapped<4> || f == &Wrapped<5> || f == &Wrapped<6> || f == &Wrapped<7> ||
         f == &Wrapped<8> || f == &Wrapped<9> || f == &Wrapped<10>;
}
int g_last_wrapped = -2;   // index of the last wrapped node (-2: not known yet)

// After each wrapped op's Prepare: once the last wrapped node is prepared,
// every node's builtin_data and the user_data of every ADD / MUL / SOFTMAX
// (the quantization parameters StaticInit and Build use) are ready, so the
// graph analysis and the L == g_seq plan are done here instead of in the
// first Invoke. Nothing here reads a tensor value (those are only known in
// Invoke); the per-inference mask check stays in Finalize.
void AfterPrepare(TfLiteContext* ctx, TfLiteNode* node) {
  if (!NPU_BERT_PLAN || g_static_done) return;
  tflite::MicroGraph& graph = tflite::GetMicroContext(ctx)->graph();
  if (graph.GetCurrentSubgraphIndex() != 0) return;
  if (!g_m) {
    if (!g_model) return;
    g_m = tflite::GetModel(g_model);
  }
  if (!g_m || !g_m->subgraphs() || g_m->subgraphs()->size() < 1) return;
  const int nops = (int)g_m->subgraphs()->Get(0)->operators()->size();
  tflite::NodeAndRegistration* nodes = graph.GetAllocations()[0].node_and_registrations;
  const int i = (int)(reinterpret_cast<tflite::NodeAndRegistration*>(node) - nodes);
  if (i < 0 || i >= nops || &nodes[i].node != node) return;
  if (g_last_wrapped == -2) {
    g_last_wrapped = -1;
    for (int k = 0; k < nops; ++k)
      if (nodes[k].registration && IsWrappedInvoke(nodes[k].registration->invoke)) g_last_wrapped = k;
  }
  if (i != g_last_wrapped) return;
  g_static_done = true;
  g_static_ok = StaticInit(ctx);
  if (!g_static_ok) return;
  // where Enter() will start the plan: the first wrapped node after g_fin
  int fa = -1;
  for (int k = g_fin + 1; k < g_nops && fa < 0; ++k)
    if (nodes[k].registration && IsWrappedInvoke(nodes[k].registration->invoke)) fa = k;
  if (fa < 0) return;
  g_fin_at = fa;
  g_pre_fin_at = fa;
  g_pre_enable = g_enable;
  g_pre_ok = true;
  RunTries(g_seq);
  SavePre();
  g_hold_pre = true;
  PrepareFusions();
  ++g_stats.prepared;
}

// After a node's own Prepare: build the lookup tables its int8 Eval will use
// (fast_ops.h), from the quantization parameters Prepare just computed. Only
// model constants are read (no tensor values), so the tables are the same as
// the ones Eval used to build itself.
void PrepareTables(int k, TfLiteContext* ctx, TfLiteNode* node) {
  const int i = NodeIndex(ctx, node);
  if (i < 0 || !node->user_data) return;
  tflite::MicroContext* mc = tflite::GetMicroContext(ctx);
  TfLiteTensor* in = mc->AllocateTempInputTensor(node, 0);
  TfLiteTensor* out = mc->AllocateTempOutputTensor(node, 0);
  const bool int8 = in && out && in->type == kTfLiteInt8 && out->type == kTfLiteInt8;
  int64_t in_n = 1, out_n = 1;
  if (in && in->dims)
    for (int a = 0; a < in->dims->size; ++a) in_n *= in->dims->data[a];
  if (out && out->dims)
    for (int a = 0; a < out->dims->size; ++a) out_n *= out->dims->data[a];
  if (in) mc->DeallocateTempTfLiteTensor(in);
  if (out) mc->DeallocateTempTfLiteTensor(out);
  if (!int8) return;
  tflite::ArithmeticParams p;
  switch (k) {
    case 0: {   // ADD: as add.cc builds op_params
      const tflite::OpDataAdd* d = static_cast<const tflite::OpDataAdd*>(node->user_data);
      p.left_shift = d->left_shift;
      p.input1_offset = d->input1_offset;
      p.input1_multiplier = d->input1_multiplier;
      p.input1_shift = d->input1_shift;
      p.input2_offset = d->input2_offset;
      p.input2_multiplier = d->input2_multiplier;
      p.input2_shift = d->input2_shift;
      fastops::PrepareScaled(i, p);
      break;
    }
    case 1: {   // SUB: as sub.cc builds op_params
      const tflite::OpDataSub* d = static_cast<const tflite::OpDataSub*>(node->user_data);
      p.left_shift = d->left_shift;
      p.input1_offset = d->input1_offset;
      p.input1_multiplier = d->input1_multiplier;
      p.input1_shift = d->input1_shift;
      p.input2_offset = d->input2_offset;
      p.input2_multiplier = d->input2_multiplier;
      p.input2_shift = d->input2_shift;
      fastops::PrepareScaled(i, p);
      break;
    }
    case 3:   // SQUARED_DIFFERENCE
      fastops::PrepareScaled(i, static_cast<const SqDiffOpData*>(node->user_data)->arithmetic_params);
      break;
    case 5: {   // MEAN (int8, different in / out quantization: the float path)
      const tflite::OpDataReduce* d = static_cast<const tflite::OpDataReduce*>(node->user_data);
      if (out_n <= 0 || in_n % out_n != 0) break;
      if (d->input_zp == d->output_zp && d->input_scale == d->output_scale) break;
      // as reference/reduce.h QuantizedMeanOrSum (mean): scale, bias
      const float scale = d->input_scale / d->output_scale;
      const float bias = -d->input_zp * scale;
      fastops::MeanPrepare(scale, bias, d->output_zp, (int32_t)(in_n / out_n));
      break;
    }
    case 6:   // SOFTMAX
      fastops::PrepareSoftmax(i, *static_cast<const tflite::SoftmaxParams*>(node->user_data));
      break;
    default:
      break;
  }
}

template <int K>
TfLiteStatus WrappedPrep(TfLiteContext* ctx, TfLiteNode* node) {
  const TfLiteStatus s = g_orig_prep[K] ? g_orig_prep[K](ctx, node) : kTfLiteOk;
  if (s == kTfLiteOk) {
    PrepareTables(K, ctx, node);
    AfterPrepare(ctx, node);
  }
  return s;
}

template <int K>
void WrapOne(ProjectOpResolver* r) {
  TfLiteRegistration* reg = const_cast<TfLiteRegistration*>(r->FindOp(kWrappedOps[K]));
  if (!reg || !reg->invoke || reg->invoke == &Wrapped<K>) return;
  g_orig[K] = reg->invoke;
  reg->invoke = &Wrapped<K>;
#if NPU_PLAN_IN_PREPARE
  g_orig_prep[K] = reg->prepare;
  reg->prepare = &WrappedPrep<K>;
#endif
  ++g_stats.wrapped;
}

}  // namespace

void Install(ProjectOpResolver* r) {
  if (!NPU_BERT_PLAN) return;
  WrapOne<0>(r); WrapOne<1>(r); WrapOne<2>(r); WrapOne<3>(r); WrapOne<4>(r); WrapOne<5>(r);
  WrapOne<6>(r); WrapOne<7>(r); WrapOne<8>(r); WrapOne<9>(r); WrapOne<10>(r);
}
namespace {
bool FeedsGemv(int i) {
  if (i < g_fin_at || i + 1 >= g_nops) return false;
  const int t = O[i].out, c = i + 1;
  if (g_cons1[t] != c || dead[c] || !has_view[c]) return false;
  if (O[c].code != BuiltinOperator_BATCH_MATMUL || O[c].in[1] != t || O[c].in[0] == t) return false;
  const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[c].node.builtin_data);
  if (!bp || bp->adj_x || bp->adj_y) return false;
  const Dims& lv = V[c][0];
  if (lv.size < 2 || lv.data[lv.size - 2] != 1) return false;
  return T[O[c].in[0]].int8 && T[t].int8;
}

size_t Bytes(int t) {
  size_t e = 1;
  if (tflite::TfLiteTypeSizeOf(g_evals[t].type, &e) != kTfLiteOk) e = 8;
  return (size_t)Prod(T[t].D, 0, T[t].rank) * e;
}
// May FC op i write [t3, t3 + size) already? Every other tensor there must be
// dead before op i (last read earlier) or written only after the TRANSPOSE
// tr (the memory planner then has t3 dead by that time). t1 / t2 are never
// written when the RESHAPE / TRANSPOSE are skipped.
bool DstFree(int i, int tr, int t1, int t2, int t3) {
  const uintptr_t a = (uintptr_t)g_evals[t3].data.data, b = a + Bytes(t3);
  if (!a) return false;
  if (g_live_used > 0 && g_live_at[i] >= 0 && tr == i + 2) {
    const int16_t* l = g_live + g_live_at[i];
    for (int k = 0; k < g_live_n[i]; ++k) {
      const uintptr_t ua = (uintptr_t)g_evals[l[k]].data.data;
      if (ua && ua < b && a < ua + Bytes(l[k])) return false;
    }
    return true;
  }
  for (int u = 0; u < g_nt; ++u) {
    if (u == t1 || u == t2 || u == t3 || T[u].is_const) continue;
    // lifetime first (cheap), then the address overlap
    const int last = g_last[u] > T[u].producer ? g_last[u] : T[u].producer;
    if (last >= 0 && last < i) continue;
    if (T[u].producer > tr) continue;
    const uintptr_t ua = (uintptr_t)g_evals[u].data.data;
    if (!ua || !(ua < b && a < ua + Bytes(u))) continue;
    return false;
  }
  return true;
}
}  // namespace

bool OutputFeedsGemv() { return g_active && FeedsGemv(g_last_idx); }

int8_t* FcWritesTransposed(const void* out, int M, int N, int* D, int* hstride) {
  if (!NPU_FC_TRANSPOSE || !g_active) return nullptr;
  const int i = g_last_idx;
  if (i < g_fin_at || i + 2 >= g_nops) return nullptr;
  if (O[i].code != BuiltinOperator_FULLY_CONNECTED || g_evals[O[i].out].data.data != out)
    return nullptr;
  const int r = i + 1, tr = i + 2, t1 = O[i].out;
  if (g_cons1[t1] != r || g_last[t1] != r || O[r].code != BuiltinOperator_RESHAPE ||
      O[r].in[0] != t1 || dead[r])
    return nullptr;
  const int t2 = O[r].out;
  if (g_cons1[t2] != tr || g_last[t2] != tr || O[tr].code != BuiltinOperator_TRANSPOSE ||
      O[tr].in[0] != t2 || dead[tr])
    return nullptr;
  const int t3 = O[tr].out;
  if (!T[t1].int8 || !T[t3].int8 || T[t2].rank != 4 || T[t3].rank != 4) return nullptr;
  const int32_t* perm = ConstI32(O[tr].in[1]);
  if (!perm || perm[0] != 0 || perm[1] != 2 || perm[2] != 1 || perm[3] != 3) return nullptr;
  if (FeedsGemv(tr)) return nullptr;   // the lazy TRANSPOSE (fastops::LazyTr) does better
  // the shapes the TRANSPOSE would see: [1, M, H, Dh] -> [1, H, M, Dh], compact
  int din[4], dout[4];
  for (int a = 0; a < 4; ++a) {
    din[a] = has_view[tr] ? V[tr][0].data[a] : T[t2].D[a];
    dout[a] = has_view[tr] ? V[tr][kSlots].data[a] : T[t3].D[a];
  }
  if (has_view[tr] && (V[tr][0].size != 4 || V[tr][kSlots].size != 4)) return nullptr;
  if (din[0] != 1 || din[1] != M || din[2] * din[3] != N || (din[3] % 16) != 0) return nullptr;
  if (dout[0] != 1 || dout[1] != din[2] || dout[2] != M || dout[3] != din[3]) return nullptr;
  if (g_fuse_ok[i] == 0) g_fuse_ok[i] = DstFree(i, tr, t1, t2, t3) ? 1 : 2;
  if (g_fuse_ok[i] != 1) return nullptr;
  *D = din[3];
  *hstride = M * din[3];
  return static_cast<int8_t*>(g_evals[t3].data.data);
}

void FcTransposedDone(const int8_t* dst, size_t n) {
  g_fuse_inf = g_stats.inferences;
  g_fuse_r = g_last_idx + 1;
  g_fuse_t = g_last_idx + 2;
  ++g_stats.fc_tr;
#if FASTOPS_VERIFY
  g_fuse_n = n;
  if (n <= sizeof(g_fuse_keep)) memcpy(g_fuse_keep, dst, n);
#else
  (void)dst;
  (void)n;
#endif
}

int8_t* BmmWritesTransposed(const void* out, int M, int N, int* row_stride) {
  if (!NPU_BMM_TRANSPOSE || !g_active) return nullptr;
  const int i = g_last_idx;
  if (i < g_fin_at || i + 1 >= g_nops || O[i].code != BuiltinOperator_BATCH_MATMUL) return nullptr;
  const int t0 = O[i].out, tr = i + 1;
  // (the TRANSPOSE's output becomes a deferred copy: it must have a reader
  // that runs later, not be a graph output)
  if (!T[t0].int8 || g_cons1[t0] != tr || g_last[t0] != tr ||
      O[tr].code != BuiltinOperator_TRANSPOSE || O[tr].in[0] != t0 || dead[tr] ||
      T[t0].rank != 4 || g_last[O[tr].out] >= g_nops)
    return nullptr;
  const int32_t* perm = ConstI32(O[tr].in[1]);
  if (!perm || perm[0] != 0 || perm[1] != 2 || perm[2] != 1 || perm[3] != 3) return nullptr;
  int din[4], dout[4];
  for (int a = 0; a < 4; ++a) {
    din[a] = has_view[tr] ? V[tr][0].data[a] : T[t0].D[a];
    dout[a] = has_view[tr] ? V[tr][kSlots].data[a] : T[O[tr].out].D[a];
  }
  if (has_view[tr] && (V[tr][0].size != 4 || V[tr][kSlots].size != 4)) return nullptr;
  if (din[0] != 1 || din[2] != M || din[3] != N || (N % 16) != 0) return nullptr;
  if (dout[0] != 1 || dout[1] != M || dout[2] != din[1] || dout[3] != N) return nullptr;
  const int H = din[1];
  int8_t* base = static_cast<int8_t*>(g_evals[t0].data.data);
  const ptrdiff_t off = static_cast<const int8_t*>(out) - base;
  const ptrdiff_t head = (ptrdiff_t)M * N;
  if (off < 0 || off % head != 0 || off / head >= H) return nullptr;
  if (off == 0) {   // first head of this op
    g_f2_inf = g_stats.inferences;
    g_f2_t = tr;
    g_f2_h = H;
    g_f2_heads = 0;
    g_f2_n = (size_t)H * head;
  } else if (g_f2_t != tr) {
    return nullptr;
  }
  *row_stride = H * N;
#if FASTOPS_VERIFY
  if (g_f2_n > sizeof(g_f2_shadow)) abort();
  base = g_f2_shadow;
#endif
  return base + (off / head) * N;
}
void BmmTransposedHead() {
  if (++g_f2_heads == g_f2_h) ++g_stats.bmm_tr;
}

namespace {
// P.V with padded rows (NPU_PV_PAD)
alignas(32) int8_t g_pv_x[8 * 128 * 128];   // P, rows of Kp bytes
alignas(32) int8_t g_pv_w[8 * 64 * 128];    // transposed V, rows of Kp bytes
int g_pv_inf = -1, g_pv_op = -1, g_pv_rows, g_pv_depth;
const void* g_pv_src;
// The BATCH_MATMUL that reads SOFTMAX s's output as its only reader (as the
// LHS, no adjoint), or -1.
int PvReader(int s) {
  const int t = O[s].out, c = g_cons1[t];
  if (c <= s || c >= g_nops || g_last[t] != c || !T[t].int8) return -1;
  if (O[c].code != BuiltinOperator_BATCH_MATMUL || O[c].in[0] != t || O[c].in[1] == t) return -1;
  const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[c].node.builtin_data);
  if (!bp || bp->adj_x || bp->adj_y) return -1;
  if (!T[O[c].in[1]].int8 || !T[O[c].out].int8) return -1;
  return c;
}
}  // namespace

int8_t* SoftmaxPadsP(const void* out, int rows, int depth) {
  if (!NPU_PV_PAD || !g_active) return nullptr;
  const int s = g_last_idx;
  if (s < g_fin_at || O[s].code != BuiltinOperator_SOFTMAX || g_evals[O[s].out].data.data != out)
    return nullptr;
  const int Kp = (depth + 7) & ~7;
  if (depth % 8 == 0 || depth > 128 || rows <= 0 || (size_t)rows * Kp > sizeof(g_pv_x)) return nullptr;
  if (g_pv_bmm[s] == 0) g_pv_bmm[s] = (int16_t)PvReader(s);
  if (g_pv_bmm[s] < 0 || dead[g_pv_bmm[s]]) return nullptr;
  g_pv_inf = g_stats.inferences;
  g_pv_op = g_pv_bmm[s];
  g_pv_src = out;
  g_pv_rows = rows;
  g_pv_depth = depth;
  return g_pv_x;
}

const int8_t* PvPaddedP(const void* p, int rows, int depth) {
  if (g_pv_inf != g_stats.inferences || g_pv_op != g_last_idx || p != g_pv_src) return nullptr;
  if (rows != g_pv_rows || depth != g_pv_depth) abort();   // P was not written in full
  return g_pv_x;
}

int8_t* PvPaddedW(int rows, int depth) {
  const int Kp = (depth + 7) & ~7;
  return (size_t)rows * Kp <= sizeof(g_pv_w) ? g_pv_w : nullptr;
}

int8_t* BmmFusesChain(const void* out, int M, int N, int* row_stride, const uint8_t** lut) {
  if (!NPU_QKT_CHAIN || !g_active || !NPU_AXI_WB || M <= 0 || N <= 0) return nullptr;
  const int i = g_last_idx;
  if (i < g_fin_at || O[i].code != BuiltinOperator_BATCH_MATMUL) return nullptr;
  int blk_idx = -1;
  for (int k = 0; k < g_nblk; ++k) {
    if (Bk[k].qkt == i) { blk_idx = k; break; }
  }
  if (blk_idx < 0) return nullptr;
  Blk& b = Bk[blk_idx];
  if (b.n <= 0 || b.const_first || dead[b.smx] || b.mask_t < 0) return nullptr;
  for (int c = 0; c < b.n; ++c)
    if (dead[b.chain[c]]) return nullptr;
  const int t0 = O[i].out;
  int din[4];
  for (int a = 0; a < 4; ++a) din[a] = has_view[i] ? V[i][kSlots].data[a] : T[t0].D[a];
  if (has_view[i] && V[i][kSlots].size != 4) return nullptr;
  if (din[0] != 1 || din[2] != M || din[3] != N) return nullptr;
  const int H = din[1];
  const int outer = H * M;
  const int N_pad4 = (N + 3) & ~3;
  // SoftmaxInt8Fast preconditions (total >= 4096, N in 1..511, outer in 1..1024, fits X_mem 0)
  if (N > 511 || outer < 1 || outer > 1024 || (size_t)outer * N < 4096 ||
      (size_t)outer * N_pad4 > sizeof(g_qkt_pad))
    return nullptr;
  const int8_t* base = static_cast<const int8_t*>(g_evals[t0].data.data);
  const ptrdiff_t off = static_cast<const int8_t*>(out) - base;
  const ptrdiff_t head = (ptrdiff_t)M * N;
  if (off < 0 || off % head != 0 || off / head >= H) return nullptr;
  const int h = (int)(off / head);
  if (T[b.mask_t].D[T[b.mask_t].rank - 1] < N) return nullptr;
  const int8_t* mask = static_cast<const int8_t*>(g_evals[b.mask_t].data.data);
  const int8_t mv = mask[0];
  for (int c = 1; c < N; ++c)
    if (mask[c] != mv) return nullptr;
  if (!BuildChainLut(b, mv)) return nullptr;
  if (h == 0) {
    g_qkt_inf = g_stats.inferences;
    g_qkt_blk = blk_idx;
    g_qkt_h = H;
    g_qkt_heads = 0;
    g_qkt_M = M;
    g_qkt_N = N;
    g_qkt_smx = b.smx;
  } else if (g_qkt_inf != g_stats.inferences || g_qkt_blk != blk_idx ||
             g_qkt_M != M || g_qkt_N != N) {
    return nullptr;
  }
  *row_stride = N_pad4;
  *lut = b.lut;
  return g_qkt_pad + (size_t)h * M * N_pad4;
}

void BmmChainHead() { ++g_qkt_heads; }

const int8_t* SoftmaxPaddedIn(const void* in, int rows, int depth) {
  if (!NPU_QKT_CHAIN || !g_active || g_qkt_inf != g_stats.inferences ||
      g_last_idx != g_qkt_smx || g_qkt_heads != g_qkt_h)
    return nullptr;
  if (in != g_evals[O[g_qkt_smx].in[0]].data.data ||
      rows != g_qkt_h * g_qkt_M || depth != g_qkt_N)
    return nullptr;
  g_qkt_inf = -1;
  return g_qkt_pad;
}

const int32_t* FoldedBias(const int8_t* filter, const int32_t* bias, int N, int K,
                          int32_t x_off, int32_t w_off) {
  if (!g_static_ok || w_off != 0 || x_off == 0) return nullptr;
  if (g_last_idx >= 0 && g_last_idx < g_nops) {
    const int idx = g_fb_op[g_last_idx];
    if (idx >= 0) {
      const FoldedEntry& e = g_fb[idx];
      if (e.filter == filter && e.bias == bias && e.N == N && e.K == K && e.x_off == x_off)
        return e.folded;
    }
  }
  return nullptr;
}

#if FASTOPS_VERIFY
const int8_t* FusedKeep() { return g_fuse_keep; }
#endif
int OutputFeedsSkipFc(const void* out, int N) {
  if (!g_static_ok || !g_active) return -1;
  const int i = g_last_idx;
  if (i < 0 || i + 1 >= g_nops || g_sf_op[i + 1] < 0 || dead[i + 1]) return -1;
  if (O[i].code != BuiltinOperator_FULLY_CONNECTED || g_evals[O[i].out].data.data != out) return -1;
#if NPU_FC_SKIP
  if (g_sf[g_sf_op[i + 1]].K != N) return -1;
#endif
  return i + 1;
}
const int8_t* TransposedWeights(const int8_t* filter, int N, int K) {
#if NPU_FC_SKIP
  if (!g_static_ok || !g_active || g_last_idx < 0 || g_last_idx >= g_nops) return nullptr;
  const int s = g_sf_op[g_last_idx];
  if (s < 0 || g_sf[s].filter != filter || g_sf[s].N != N || g_sf[s].K != K) return nullptr;
  return g_sf_wt[s];
#else
  return nullptr;
#endif
}
int InferenceCount() { return g_stats.inferences; }
int CurrentNode() { return g_cur_node; }
int CurrentOp() { return (g_static_ok && g_active) ? g_last_idx : -1; }
int OutputIsGemvRhsVia(const void* out) {
  if (!g_active) return -1;
  const int i = g_last_idx;
  if (i < g_fin_at || i + 3 >= g_nops) return -1;
  if (O[i].code != BuiltinOperator_FULLY_CONNECTED || g_evals[O[i].out].data.data != out) return -1;
  const int t1 = O[i].out, r = i + 1;
  if (g_cons1[t1] != r || dead[r] || O[r].code != BuiltinOperator_RESHAPE) return -1;
  const int t2 = O[r].out, tr = i + 2;
  if (g_cons1[t2] != tr || dead[tr] || O[tr].code != BuiltinOperator_TRANSPOSE) return -1;
  const int t3 = O[tr].out, c = i + 3;
  if (g_cons1[t3] != c || dead[c] || !has_view[c]) return -1;
  if (O[c].code != BuiltinOperator_BATCH_MATMUL || O[c].in[1] != t3 || O[c].in[0] == t3) return -1;
  const auto* bp = static_cast<const TfLiteBatchMatMulParams*>(g_nodes[c].node.builtin_data);
  if (!bp || bp->adj_x || bp->adj_y) return -1;
  const Dims& lv = V[c][0];
  if (lv.size < 2 || lv.data[lv.size - 2] != 1) return -1;
  return (T[O[c].in[0]].int8 && T[t3].int8) ? c : -1;
}
void SetModel(const void* model_data) { g_m = tflite::GetModel(model_data); }
void SetMask(unsigned bits) { g_enable = bits & 7; }
const Stats& GetStats() { return g_stats; }

}  // namespace bertplan
