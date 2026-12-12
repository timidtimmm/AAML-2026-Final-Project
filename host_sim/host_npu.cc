// Functional model of NPU.v for the host build (cfu_raw_op -> software_cfu_raw).
// Mirrors the hardware's buffers and instruction semantics, so the kernel code
// that drives the NPU can be checked against the golden outputs on the PC.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfu.h"

namespace {
uint32_t X_mem[65536];
uint32_t W_mem[16][512];
int32_t C_mem[16][512];
unsigned long long n_ops[5];
unsigned long long run_cycles;

void die(const char* msg) { fprintf(stderr, "NPU model: %s\n", msg); exit(2); }

int8_t byte(uint32_t w, int i) { return (int8_t)(w >> (8 * i)); }
}  // namespace

uint32_t software_cfu_raw(uint32_t funct3, uint32_t funct7, CfuWord rs1, CfuWord rs2) {
  (void)funct7;
  if (funct3 < 5) n_ops[funct3]++;
  switch (funct3) {
    case 1: {  // LOAD_X
      if (rs1 & 3) die("LOAD_X unaligned");
      uint32_t n = (uint32_t)rs2 & 0x1ffff;
      if (n > 65536) die("LOAD_X too long");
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
      uint32_t M = rs1 & 0x1ff, ones = (rs1 >> 16) & 1, kw = rs2 & 0x3ff;
      if (M + ones > 512 || (M + ones) * kw > 65536) die("RUN too big");
      run_cycles += (M + ones) * kw + 7;
      for (uint32_t m = 0; m < M + ones; ++m)
        for (int l = 0; l < 16; ++l) {
          int32_t acc = 0;
          for (uint32_t q = 0; q < kw; ++q) {
            uint32_t x = (m == M) ? 0x01010101u : X_mem[m * kw + q];
            uint32_t w = W_mem[l][q];
            for (int i = 0; i < 4; ++i) acc += byte(x, i) * byte(w, i);
          }
          C_mem[l][m] = acc;
        }
      return 0;
    }
    case 4:  // READ_C
      return (uint32_t)C_mem[rs2 & 15][rs1 & 0x1ff];
    default:
      return 0;
  }
}

void npu_model_report() {
  fprintf(stderr, "NPU ops: LOAD_X=%llu LOAD_W=%llu RUN=%llu READ_C=%llu, RUN cycles=%llu\n",
          n_ops[1], n_ops[2], n_ops[3], n_ops[4], run_cycles);
}
