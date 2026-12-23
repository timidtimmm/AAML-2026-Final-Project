// Host (x86) harness: runs the BERT model with the same TFLM sources/patches
// as the board, so kernel changes can be checked in minutes instead of hours.
//   ./bert_host dump        -> list every op with tensor shapes / types
//   ./bert_host run [N...]  -> run samples (default all 5) and check golden
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <chrono>

#include "model_io.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#include "fast_ops.h"
#include "npu_gemm.h"
#include "bert_plan.h"
#include "npu_gemm.h"

extern void reset_profile_state();
extern void print_profile_summary();
extern void npu_model_report();

static std::vector<uint8_t> load_file(const char* path) {
  FILE* f = fopen(path, "rb");
  if (!f) { perror(path); exit(1); }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(n + 16);
  // keep 16-byte alignment like the board build
  size_t off = (16 - ((uintptr_t)buf.data() & 15)) & 15;
  if (fread(buf.data() + off, 1, n, f) != (size_t)n) { perror("read"); exit(1); }
  fclose(f);
  if (off) memmove(buf.data(), buf.data() + off, n);  // vector data is already aligned on glibc
  buf.resize(n);
  return buf;
}

static void print_tensor(const tflite::SubGraph* sg, int idx) {
  if (idx < 0) { printf("  -"); return; }
  auto* t = sg->tensors()->Get(idx);
  printf("  [%s", tflite::EnumNameTensorType(t->type()));
  if (t->shape()) for (auto d : *t->shape()) printf(" %d", d);
  printf("]");
  auto* q = t->quantization();
  if (q && q->scale() && q->scale()->size() > 0) {
    printf(" q(n=%u zp=%lld)", q->scale()->size(),
           q->zero_point() && q->zero_point()->size() ? (long long)q->zero_point()->Get(0) : 0LL);
  }
}

static void dump(const tflite::Model* model) {
  auto* sg = model->subgraphs()->Get(0);
  auto* ops = sg->operators();
  for (unsigned i = 0; i < ops->size(); ++i) {
    auto* op = ops->Get(i);
    auto* oc = model->operator_codes()->Get(op->opcode_index());
    int code = std::max<int>(oc->builtin_code(), oc->deprecated_builtin_code());
    printf("%4u %-18s", i, tflite::EnumNameBuiltinOperator((tflite::BuiltinOperator)code));
    for (auto in : *op->inputs()) print_tensor(sg, in);
    printf("  ->");
    for (auto out : *op->outputs()) print_tensor(sg, out);
    if (code == tflite::BuiltinOperator_BATCH_MATMUL) {
      auto* o = op->builtin_options_as_BatchMatMulOptions();
      if (o) printf("  adjx=%d adjy=%d", o->adj_x(), o->adj_y());
    }
    if (code == tflite::BuiltinOperator_FULLY_CONNECTED) {
      auto* o = op->builtin_options_as_FullyConnectedOptions();
      if (o) printf("  act=%d keep=%d", (int)o->fused_activation_function(), o->keep_num_dims());
    }
    printf("\n");
  }
}

int main(int argc, char** argv) {
  const char* model_path = getenv("MODEL") ? getenv("MODEL")
      : "../Platform/sw/models/bert_medium_int8.tflite";
  std::vector<uint8_t> data = load_file(model_path);
  const tflite::Model* model = tflite::GetModel(data.data());

  if (argc > 1 && strcmp(argv[1], "dump") == 0) { dump(model); return 0; }

  bertplan::SetModel(data.data());
  if (getenv("BERTPLAN")) bertplan::SetMask((unsigned)atoi(getenv("BERTPLAN")));
  static uint8_t* arena = (uint8_t*)aligned_alloc(16, TENSOR_ARENA_SIZE);
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interp(model, resolver, arena, TENSOR_ARENA_SIZE);
  if (interp.AllocateTensors() != kTfLiteOk) { printf("AllocateTensors failed\n"); return 1; }
  printf("arena used: %u bytes\n", (unsigned)interp.arena_used_bytes());
  printf("prepared tables: %ld built for %ld nodes, %d MEAN threshold sets\n",
         fastops::TableStats().prep_builds, fastops::TableStats().prep_nodes, fastops::MeanTablesUsed());

  // fuzz N: random token ids / attention masks, checks fast kernels vs reference
  if (argc > 2 && strcmp(argv[1], "fuzz") == 0) {
    const int n = atoi(argv[2]);
    srand(12345);
    for (int s = 0; s < n; ++s) {
      TfLiteTensor* in[2] = {interp.input(0), interp.input(1)};
      const int len = 2 + rand() % 124;
      for (int t = 0; t < 2; ++t) {
        int32_t* d = in[t]->data.i32;
        const bool is_mask = in[t]->name && strstr(in[t]->name, "attention_mask");
        for (int i = 0; i < 125; ++i) {
          if (is_mask) d[i] = i < len ? 1 : 0;
          else d[i] = i == 0 ? 101 : (i < len - 1 ? 1000 + rand() % 29000 : (i == len - 1 ? 102 : 0));
        }
      }
      if (interp.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
      const int8_t* o = interp.output(0)->data.int8;
      printf("fuzz %d len=%d ok out=%d %d\n", s, len, o[0], o[1]);
    }
#if FASTOPS_VERIFY
    printf("verified fast-kernel calls: %ld\n", fastops::VerifiedCalls());
  printf("G2 colsums: captured %ld used %ld (op %d)\n", gemm_colsums().captured, gemm_colsums().used, gemm_colsums().op);
  printf("FC->TRANSPOSE fused %d checked %d\n", bertplan::GetStats().fc_tr, bertplan::GetStats().fc_tr_checked);
  printf("BMM->TRANSPOSE fused %d checked %d\n", bertplan::GetStats().bmm_tr, bertplan::GetStats().bmm_tr_checked);
  printf("P.V padded heads %ld\n", pv_pad().heads);
  printf("LayerNorm fused %d checked %d\n", bertplan::GetStats().ln_fused, bertplan::GetStats().ln_checked);
  printf("VEC row sums: captured %ld used %ld\n", fastops::VecRows().captured, fastops::VecRows().used);
  printf("FC column skip: used %ld dense %ld, columns kept %ld / %ld\n", fc_skip_stats().used, fc_skip_stats().dense, fc_skip_stats().cols_kept, fc_skip_stats().cols_all);
  printf("tables built during Invoke: %ld\n", fastops::TableStats().invoke_builds);
    printf("bucketed requant tables built: %ld, avg buckets %ld\n", fastops::MonoStats()[0], fastops::MonoStats()[1] / (fastops::MonoStats()[0] ? fastops::MonoStats()[0] : 1));
#endif
    return 0;
  }

  // cmp N: random inputs, plan (A+B+C and each subset) vs full computation;
  // the int8 logits must be identical.
  if (argc > 2 && strcmp(argv[1], "cmp") == 0) {
    const int n = atoi(argv[2]);
    srand(argc > 3 ? atoi(argv[3]) : 777);
    int bad = 0;
    for (int s = 0; s < n; ++s) {
      TfLiteTensor* in[2] = {interp.input(0), interp.input(1)};
      const int kind = s % 5;   // 0..2 normal, 3 full length, 4 odd masks
      int len = kind == 3 ? 125 : 1 + rand() % (kind == 0 ? 24 : 125);
      // (inputs are overwritten during Invoke: keep a copy)
      int32_t saved_in[2][125];
      for (int t = 0; t < 2; ++t) {
        int32_t* d = saved_in[t];
        const bool is_mask = in[t]->name && strstr(in[t]->name, "attention_mask");
        for (int i = 0; i < 125; ++i) {
          if (is_mask) d[i] = kind == 4 ? (rand() % 4 != 0) : (i < len ? 1 : 0);
          else d[i] = i == 0 ? 101 : (i < len - 1 ? 1000 + rand() % 29000 : (i == len - 1 ? 102 : rand() % 3 ? 0 : rand() % 30000));
        }
      }
      auto load = [&]() { for (int t = 0; t < 2; ++t) memcpy(in[t]->data.i32, saved_in[t], sizeof(saved_in[t])); };
      int8_t ref[2], got[2];
      bertplan::SetMask(0);
      load();
      if (interp.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
      memcpy(ref, interp.output(0)->data.int8, 2);
      const unsigned m = s % 8 == 7 ? (unsigned)(1 + rand() % 6) : 7u;
      bertplan::SetMask(m);
      load();
      if (interp.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
      memcpy(got, interp.output(0)->data.int8, 2);
      const bertplan::Stats& st = bertplan::GetStats();
      const bool ok = memcmp(ref, got, 2) == 0;
      bad += !ok;
      printf("cmp %d kind=%d len=%d mask=%u -> L=%d flags=%d dead=%d reduced=%d  ref=%d,%d got=%d,%d %s\n",
             s, kind, len, m, st.last_L, st.last_flags, st.ops_dead, st.ops_reduced,
             ref[0], ref[1], got[0], got[1], ok ? "OK" : "MISMATCH");
    }
    printf("cmp mismatches: %d / %d\n", bad, n);
    return bad != 0;
  }

  std::vector<int> samples;
  for (int i = 2; i < argc; ++i) samples.push_back(atoi(argv[i]));
  if (samples.empty()) for (size_t i = 0; i < model_io_sample_count(); ++i) samples.push_back(i);

  reset_profile_state();
  for (int s : samples) {
    printf("=== sample %d ===\n", s);
    model_io_prepare_input(interp.input(0), s);
    model_io_prepare_input(interp.input(1), s);
    auto t0 = std::chrono::steady_clock::now();
    if (interp.Invoke() != kTfLiteOk) { printf("Invoke failed\n"); return 1; }
    auto t1 = std::chrono::steady_clock::now();
    model_io_verify_output(interp.output(0), s);
    { const bertplan::Stats& st = bertplan::GetStats();
      printf("plan: L=%d flags=%d dead ops=%d reduced ops=%d prepared=%d\n", st.last_L, st.last_flags, st.ops_dead, st.ops_reduced, st.prepared); }
    printf("host time %.1f s\n", std::chrono::duration<double>(t1 - t0).count());
  }
  print_profile_summary();
  npu_model_report();
#if FASTOPS_VERIFY
  printf("verified fast-kernel calls: %ld\n", fastops::VerifiedCalls());
  printf("G2 colsums: captured %ld used %ld (op %d)\n", gemm_colsums().captured, gemm_colsums().used, gemm_colsums().op);
  printf("FC->TRANSPOSE fused %d checked %d\n", bertplan::GetStats().fc_tr, bertplan::GetStats().fc_tr_checked);
  printf("BMM->TRANSPOSE fused %d checked %d\n", bertplan::GetStats().bmm_tr, bertplan::GetStats().bmm_tr_checked);
  printf("P.V padded heads %ld\n", pv_pad().heads);
  printf("LayerNorm fused %d checked %d\n", bertplan::GetStats().ln_fused, bertplan::GetStats().ln_checked);
  printf("VEC row sums: captured %ld used %ld\n", fastops::VecRows().captured, fastops::VecRows().used);
  printf("FC column skip: used %ld dense %ld, columns kept %ld / %ld\n", fc_skip_stats().used, fc_skip_stats().dense, fc_skip_stats().cols_kept, fc_skip_stats().cols_all);
  printf("bucketed requant tables built: %ld, avg buckets %ld\n", fastops::MonoStats()[0], fastops::MonoStats()[1] / (fastops::MonoStats()[0] ? fastops::MonoStats()[0] : 1));
#endif
  return 0;
}

extern "C" void DebugLog(const char* s) { fputs(s, stderr); }
