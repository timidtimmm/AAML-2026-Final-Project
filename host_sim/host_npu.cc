// Functional model of NPU.v for the host build (cfu_raw_op -> software_cfu_raw).
// Mirrors the hardware's buffers and instruction semantics, so the kernel code
// that drives the NPU can be checked against the golden outputs on the PC.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace {
uint32_t X_mem[65536];
uint32_t W_mem[16][512];
int32_t C_mem[16][512];
int32_t chan[16], row_mem[512];
int32_t q_mult, q_shift, q_off, q_min = -128, q_max = 127;
bool row_en;
uint32_t B_mem[16384];
int32_t vt1[256], vt2[256];
int v_kind;
uint32_t v_Ha = 1, v_Pa = 1, v_Hb = 1, v_Pb = 1, v_ha, v_pa, v_hb, v_pb;
bool q_mode;                       // VEC READ pops QSTART results
uint32_t q_rows, q_groups, q_m, q_g;

uint32_t requant_word(uint32_t m, uint32_t g) {
  uint32_t w = 0;
  for (int j = 0; j < 4; ++j) {
    const int l = 4 * g + j;
    const int32_t v = C_mem[l][m] + chan[l] + (row_en ? row_mem[m] : 0);
    int32_t o = tflite::MultiplyByQuantizedMultiplier(v, q_mult, q_shift) + q_off;
    if (o < q_min) o = q_min;
    if (o > q_max) o = q_max;
    w |= (uint32_t)(uint8_t)o << (8 * j);
  }
  return w;
}
unsigned long long n_ops[8];
unsigned long long run_cycles;

void die(const char* msg) { fprintf(stderr, "NPU model: %s\n", msg); exit(2); }

int8_t byte(uint32_t w, int i) { return (int8_t)(w >> (8 * i)); }
}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  (void)funct7;
  if (funct3 < 8) n_ops[funct3]++;
  switch (funct3) {
    case 1: {  // LOAD_X
      if (rs1 & 3) die("LOAD_X unaligned");
      uint32_t n = (uint32_t)rs2 & 0x1ffff;
      if (rs2 & 0x80000000u) {
        if (n > 16384) die("LOAD_X(B) too long");
        memcpy(B_mem, (const void*)rs1, n * 4);
        return 0;
      }
      if (n > 32768) die("LOAD_X too long");
      memcpy(X_mem, (const void*)rs1, n * 4);
      return 0;
    }
    case 2: {  // LOAD_W
      if (rs1 & 3) die("LOAD_W unaligned");
      uint32_t kw = rs2 & 0x3ff, lanes = (rs2 >> 16) & 0x1f;
      if (kw > 512 || lanes > 16) die("LOAD_W too big");
      const uint32_t* p = (const uint32_t*)rs1;
      for (uint32_t l = 0; l < lanes; ++l)
        for (uint32_t q = 0; q < kw; ++q) W_mem[l][q] = *p++;
      return 0;
    }
    case 3: {  // RUN
      uint32_t M = rs1 & 0x1ff, ones = (rs1 >> 16) & 1, onesw = (rs1 >> 17) & 1, kw = rs2 & 0x3ff;
      if (M + ones > 512 || (M + ones) * kw > 32768) die("RUN too big");
      run_cycles += (M + ones) * kw + 7;
      for (uint32_t m = 0; m < M + ones; ++m)
        for (int l = 0; l < 16; ++l) {
          int32_t acc = 0;
          for (uint32_t q = 0; q < kw; ++q) {
            uint32_t x = (m == M) ? 0x01010101u : X_mem[m * kw + q];
            uint32_t w = onesw ? 0x01010101u : W_mem[l][q];
            for (int i = 0; i < 4; ++i) acc += byte(x, i) * byte(w, i);
          }
          C_mem[l][m] = acc;
        }
      return 0;
    }
    case 4:  // READ_C
      return (uint32_t)C_mem[rs2 & 15][rs1 & 0x1ff];
    case 5:  // QSTART
      q_rows = rs1 & 0x1ff; q_groups = rs2 & 7; q_m = q_g = 0; q_mode = true;
      return 0;
    case 6: {  // SET
      const uint32_t sel = rs1;
      if ((sel >> 12 & 15) == 0) chan[sel & 15] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 1) row_mem[sel & 0x1ff] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 3) vt1[sel & 255] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 4) vt2[sel & 255] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 5) {
        switch (sel & 7) {
          case 0: v_kind = rs2 & 3; break;
          case 1: v_Ha = rs2 & 0x1ffff; break;
          case 2: v_Pa = rs2 & 0x1ffff; break;
          case 3: v_Hb = rs2 & 0x1ffff; break;
          default: v_Pb = rs2 & 0x1ffff; break;
        }
      }
      else if ((sel >> 12 & 15) == 2) {
        switch (sel & 7) {
          case 0: q_mult = (int32_t)rs2; break;
          case 1: q_shift = (int32_t)rs2; break;
          case 2: q_off = (int32_t)rs2; break;
          case 3: q_min = (int32_t)rs2; break;
          case 4: q_max = (int32_t)rs2; break;
          default: row_en = rs2 & 1; break;
        }
      }
      return 0;
    }
    case 7: {  // VEC
      if ((rs1 & 3) == 0) { v_ha = v_pa = v_hb = v_pb = 0; q_mode = false; return 0; }   // START
      if ((rs1 & 3) == 2) { q_mode = false; return 0; }                                 // STOP
      if (q_mode) {
        if (q_m >= q_rows) die("QSTART read past the end");
        const uint32_t w = requant_word(q_m, q_g);
        if (++q_g == q_groups) { q_g = 0; ++q_m; }
        return w;
      }
      uint32_t w = 0;
      for (int j = 0; j < 4; ++j) {
        if (v_pa >= 131072 || v_pb >= 65536) die("VEC index");
        const int8_t a = (int8_t)(X_mem[v_pa >> 2] >> (8 * (v_pa & 3)));
        const int8_t b = (int8_t)(B_mem[v_pb >> 2] >> (8 * (v_pb & 3)));
        const int32_t ta = vt1[a + 128], tb = vt2[b + 128];
        int32_t s;
        switch (v_kind) {
          case 0: s = ta + tb; break;
          case 1: s = ta - tb; break;
          case 2: s = ta * tb; break;
          default: s = (ta - tb) * (ta - tb); break;
        }
        int32_t o = tflite::MultiplyByQuantizedMultiplier(s, q_mult, q_shift) + q_off;
        if (o < q_min) o = q_min;
        if (o > q_max) o = q_max;
        w |= (uint32_t)(uint8_t)o << (8 * j);
        if (++v_ha == v_Ha) { v_ha = 0; if (++v_pa == v_Pa) v_pa = 0; }
        if (++v_hb == v_Hb) { v_hb = 0; if (++v_pb == v_Pb) v_pb = 0; }
      }
      return w;
    }
    default:
      return 0;
  }
}

void npu_model_report() {
  fprintf(stderr, "NPU ops: LOAD_X=%llu LOAD_W=%llu RUN=%llu READ_C=%llu READ_Q=%llu SET=%llu VEC=%llu, RUN cycles=%llu\n",
          n_ops[1], n_ops[2], n_ops[3], n_ops[4], n_ops[5], n_ops[6], n_ops[7], run_cycles);
}
