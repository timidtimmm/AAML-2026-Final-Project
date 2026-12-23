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
uint32_t W_mem[2][24][512];
int32_t C_mem[2][24][512];
int32_t chan[24], row_mem[512];
int32_t q_mult, q_shift, q_off, q_min = -128, q_max = 127;
bool row_en;
uint32_t B_mem[16384];
int32_t vt1[256], vt2[256];
int v_kind;
uint32_t v_Ha = 1, v_Pa = 1, v_Hb = 1, v_Pb = 1, v_ha, v_pa, v_hb, v_pb;
bool q_mode;                       // VEC READ pops QSTART results
uint32_t v_rlen, v_rcnt, v_row;    // VEC row sums (READ_RSUM)
int32_t v_racc, rsum_mem[256];
bool v_nof, v_keep;                // no-FIFO (engine runs N elements by itself), keep (words -> B_mem)
uint32_t v_n, v_lr;                // N; LayerNorm row (a wraps)
// LayerNorm tail (kind 4)
int32_t ln_p[32], lnT[256], lnC[512];
uint16_t lnR[256];
int8_t vec_last[65536];            // results of the last no-FIFO run (host checks)
// SMX (softmax)
uint32_t sm_expT[256], sm_accT[256];
int sm_L, sm_rows;
int8_t sm_max[1024];
uint32_t sm_sum[1024], sm_scale[1024];
int sm_exp[1024];
bool sm_mode;                      // VEC READ pops SMX pass-B results
int sm_e;
uint32_t next_word();
uint32_t q_rows, q_groups, q_m, q_g, q_bank;
uintptr_t wb_addr = 0;
uint32_t wb_stride = 0, wb_row_words = 0, wb_rows = 0;
bool wb_en = false, sm_pad4 = false, sm_in_pad4 = false, q_lut_en = false;
uint8_t qlut[256];
int32_t q_csum[24];
uint32_t q_alive;                  // lanes that produced something other than -128 since QSTART
uint32_t col_bm[64];               // column bitmap (packing LOAD_X, gathering LOAD_W)
uint32_t xc_words = 512;           // words per X row for the packing LOAD_X

int8_t smx_elem(int e) {
  const int r = e / sm_L, c = e % sm_L;
  const int rstep = sm_in_pad4 ? ((sm_L + 3) & ~3) : sm_L;
  const int idx = r * rstep + c;
  const int8_t x = (int8_t)(X_mem[idx >> 2] >> (8 * (idx & 3)));
  const uint64_t p = (uint64_t)sm_expT[(uint8_t)(sm_max[r] - x)] * sm_scale[r] + (1ull << 30);
  const uint32_t h = (uint32_t)(p >> 31);
  const uint32_t msk = (uint32_t)((1ull << sm_exp[r]) - 1);
  const uint32_t res = (h >> sm_exp[r]) + ((h & msk) > (msk >> 1) ? 1 : 0);
  int32_t o = (int32_t)res - 128;
  return (int8_t)(o > 127 ? 127 : o);
}

void wb_write_word(uint32_t r, uint32_t cw, uint32_t w) {
  uint32_t* p = reinterpret_cast<uint32_t*>(wb_addr + (size_t)r * wb_stride + (size_t)cw * 4);
  *p = w;
}

uint32_t requant_word(uint32_t m, uint32_t g) {
  uint32_t w = 0;
  for (int j = 0; j < 4; ++j) {
    const int l = 4 * g + j;
    const int32_t v = C_mem[q_bank][l][m] + chan[l] + (row_en ? row_mem[m] : 0);
    int32_t o = tflite::MultiplyByQuantizedMultiplier(v, q_mult, q_shift) + q_off;
    if (o < q_min) o = q_min;
    if (o > q_max) o = q_max;
    uint8_t ob = (uint8_t)o;
    if (q_lut_en) ob = qlut[(uint8_t)(ob + 128)];
    q_csum[l] += (int8_t)ob;
    if (ob != 0x80) q_alive |= 1u << l;
    w |= (uint32_t)ob << (8 * j);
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
    case 0: {  // SMX
      const uint32_t sub = (uint32_t)rs1 >> 28;
      auto xb = [](int e) { return (int8_t)(X_mem[e >> 2] >> (8 * (e & 3))); };
      if (sub == 5) { ((rs1 & 0x100) ? sm_accT : sm_expT)[rs1 & 255] = (uint32_t)rs2; return 0; }
      if (sub == 1) {   // START_A: pass A done right away
        sm_L = rs1 & 0x1ff; sm_in_pad4 = (rs1 & (1u << 24)) != 0; sm_rows = rs2 & 0x7ff;
        const int rstep = sm_in_pad4 ? ((sm_L + 3) & ~3) : sm_L;
        if (sm_L * sm_rows > 131072 || sm_rows > 1024) die("SMX too big");
        for (int r = 0; r < sm_rows; ++r) {
          int8_t mx = -128;
          for (int c = 0; c < sm_L; ++c) {
            const int8_t x = xb(r * rstep + c);
            if (x > mx) mx = x;
          }
          uint32_t sum = 0;
          for (int c = 0; c < sm_L; ++c) sum += sm_accT[(uint8_t)(mx - xb(r * rstep + c))];
          sm_max[r] = mx; sm_sum[r] = sum;
        }
        return 0;
      }
      if (sub == 2) { if ((int)(rs2 & 0x7ff) >= sm_rows) die("SMX READ_SUM row"); return sm_sum[rs2 & 0x3ff]; }
      if (sub == 3) { sm_exp[rs1 & 0x3ff] = (rs1 >> 16) & 31; sm_scale[rs1 & 0x3ff] = (uint32_t)rs2 & 0x7fffffffu; return 0; }
      if (sub == 4) {
        sm_pad4 = (rs1 & 1) != 0;
        sm_mode = true; q_mode = false; sm_e = 0;
        if (wb_en && sm_L > 0 && sm_rows > 0) {
          uint32_t wc = 0;
          if (sm_pad4) {
            for (int r = 0; r < sm_rows; ++r) {
              for (int c = 0; c < sm_L; c += 4) {
                uint32_t w = 0;
                if (rs1 & 2)   // padding bytes -128
                  for (int j = 0; j < 4; ++j)
                    if (c + j >= sm_L) w |= 0x80u << (8 * j);
                for (int j = 0; j < 4 && c + j < sm_L; ++j)
                  w |= (uint32_t)(uint8_t)smx_elem(r * sm_L + c + j) << (8 * j);
                wb_write_word(0, wc++, w);
              }
            }
          } else {
            for (uint32_t w = 0; w < wb_row_words; ++w) wb_write_word(0, w, next_word());
          }
          wb_en = false;
        }
        return 0;
      }
      return 0;
    }
    case 1: {  // LOAD_X
      if (rs1 & 3) die("LOAD_X unaligned");
      uint32_t n = (uint32_t)rs2 & 0x1ffff;
      if (rs2 & 0x80000000u) {
        if (n > 16384) die("LOAD_X(B) too long");
        memcpy(B_mem, (const void*)rs1, n * 4);
        return 0;
      }
      if (rs2 & 0x20000000u) {   // keep only the columns set in col_bm, pad each row to 8 bytes with -128
        if (xc_words < 4 || n % xc_words) die("packing LOAD_X: rows");
        const uint8_t* p = (const uint8_t*)rs1;
        uint8_t* d = reinterpret_cast<uint8_t*>(X_mem);
        size_t o = 0;
        for (uint32_t r = 0; r < n / xc_words; ++r, p += 4 * xc_words) {
          for (uint32_t k = 0; k < 4 * xc_words; ++k)
            if (col_bm[k >> 5] >> (k & 31) & 1) { if (o >= sizeof(X_mem)) die("packing LOAD_X"); d[o++] = p[k]; }
          while (o & 7) d[o++] = 0x80;
        }
        return 0;
      }
      if (n > 65536) die("LOAD_X too long");
      memcpy(X_mem, (const void*)rs1, n * 4);
      return 0;
    }
    case 2: {  // LOAD_W
      if (rs1 & 3) die("LOAD_W unaligned");
      uint32_t kw = rs2 & 0x3ff, lanes = (rs2 >> 16) & 0x1f, wb = (rs2 >> 24) & 1;
      if (rs2 & 0x80000000u) {   // gather: one burst per column set in col_bm, from WT[k][n] (512 bytes per k)
        const uint32_t beats = (rs2 >> 16) & 0xff;
        if (kw == 0 || beats == 0 || beats > 128 || ((beats + 5) / 6) * kw > 256) die("LOAD_W gather size");
        uint32_t i = 0;
        for (uint32_t k = 0; k < 2048; ++k) {
          if (!(col_bm[k >> 5] >> (k & 31) & 1)) continue;
          const uint8_t* p = (const uint8_t*)rs1 + (size_t)k * 512;
          if ((((uintptr_t)p & 4095) + beats * 4) > 4096) die("LOAD_W gather crosses 4 KB");
          if (i / 8 >= kw) die("LOAD_W gather: more columns than pairs");
          for (uint32_t b = 0; b < beats * 4; ++b) {
            const uint32_t lane = b % 24, pair = (b / 24) * kw + i / 8;
            reinterpret_cast<uint8_t*>(&W_mem[wb][lane][2 * pair])[i & 7] = p[b];
          }
          ++i;
        }
        return 0;
      }
      if (kw > 512 || lanes > 24) die("LOAD_W too big");
      const uint32_t* p = (const uint32_t*)rs1;
      for (uint32_t l = 0; l < lanes; ++l)
        for (uint32_t q = 0; q < kw; ++q) W_mem[wb][l][q] = *p++;
      return 0;
    }
    case 3: {  // RUN
      uint32_t M = rs1 & 0x1ff, ones = (rs1 >> 16) & 1, onesw = (rs1 >> 17) & 1, kw = rs2 & 0x3ff;
      const uint32_t wb = (rs1 >> 18) & 1, cb = (rs1 >> 19) & 1;
      if (M + ones > 256 || M * kw > 65536) die("RUN too big");
      if (kw & 1) die("RUN Kw must be even (word pairs)");
      const uint32_t base = 2 * ((rs2 >> 16) & 0xff);
      if (base + kw > 512) die("RUN base");
      run_cycles += (M + ones) * (kw / 2) + 8;
      for (uint32_t m = 0; m < M + ones; ++m)
        for (int l = 0; l < 24; ++l) {
          int32_t acc = 0;
          for (uint32_t q = 0; q < kw; ++q) {
            uint32_t x = (m == M) ? 0x01010101u : X_mem[m * kw + q];
            uint32_t w = onesw ? 0x01010101u : W_mem[wb][l][base + q];
            for (int i = 0; i < 4; ++i) acc += byte(x, i) * byte(w, i);
          }
          C_mem[cb][l][m] = acc;
        }
      return 0;
    }
    case 4:  // READ_C
      if ((rs1 & (1u << 10)) && (rs2 & 31) == 31) return q_alive;
      if ((rs2 & 31) >= 24) die("READ_C lane");
      if (rs1 & (1u << 10)) return (uint32_t)q_csum[rs2 & 31];
      return (uint32_t)C_mem[(rs1 >> 9) & 1][rs2 & 31][rs1 & 0x1ff];
    case 5:  // QSTART
      q_rows = rs1 & 0x1ff; q_bank = (rs1 >> 9) & 1; q_groups = rs2 & 7; q_m = q_g = 0; q_mode = true;
      memset(q_csum, 0, sizeof(q_csum));
      q_alive = 0;
      if (wb_en && q_rows > 0 && q_groups > 0) {
        for (uint32_t m = 0; m < q_rows; ++m)
          for (uint32_t g = 0; g < q_groups; ++g)
            wb_write_word(m, g, requant_word(m, g));
        wb_en = false;
      }
      return 0;
    case 6: {  // SET
      const uint32_t sel = rs1;
      if ((sel >> 12 & 15) == 0) { if ((sel & 31) < 24) chan[sel & 31] = (int32_t)rs2; }
      else if ((sel >> 12 & 15) == 1) row_mem[sel & 0x1ff] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 3) vt1[sel & 255] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 4) vt2[sel & 255] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 5) {
        switch (sel & 7) {
          case 0: v_kind = rs2 & 7; break;
          case 1: v_Ha = rs2 & 0x1ffff; break;
          case 2: v_Pa = rs2 & 0x1ffff; break;
          case 3: v_Hb = rs2 & 0x1ffff; break;
          case 4: v_Pb = rs2 & 0x1ffff; break;
          case 5: v_rlen = rs2 & 0x1ffff; break;
          case 6: v_nof = rs2 & 1; v_keep = (rs2 >> 1) & 1; break;
          default: v_n = rs2 & 0x1ffff; break;
        }
      }
      else if ((sel >> 12 & 15) == 6) ln_p[sel & 31] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 7) lnT[sel & 255] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 8) lnC[sel & 511] = (int32_t)rs2;
      else if ((sel >> 12 & 15) == 9) lnR[sel & 255] = (uint16_t)rs2;
      else if ((sel >> 12 & 15) == 10) {
        switch (sel & 3) {
          case 0: wb_addr = rs2; break;
          case 1: wb_stride = (uint32_t)rs2 & 0xffffu; break;
          case 2: wb_row_words = (uint32_t)rs2 & 0x1ffffu; break;
          default: wb_rows = (uint32_t)rs2 & 0x3ffu; wb_en = (wb_rows != 0); break;
        }
      }
      else if ((sel >> 12 & 15) == 12) {
        if (sel & 64) xc_words = ((uint32_t)rs2 & 0x1ff) + 1;
        else col_bm[sel & 63] = (uint32_t)rs2;
      }
      else if ((sel >> 12 & 15) == 11) { qlut[sel & 255] = (uint8_t)rs2; }
      else if ((sel >> 12 & 15) == 2) {
        switch (sel & 7) {
          case 0: q_mult = (int32_t)rs2; break;
          case 1: q_shift = (int32_t)rs2; break;
          case 2: q_off = (int32_t)rs2; break;
          case 3: q_min = (int32_t)rs2; break;
          case 4: q_max = (int32_t)rs2; break;
          case 5: row_en = rs2 & 1; break;
          case 6: q_lut_en = rs2 & 1; break;
          default: break;
        }
      }
      return 0;
    }
    case 7: {  // VEC
      if ((rs1 & 3) == 0) {   // START
        v_ha = v_pa = v_hb = v_pb = 0; q_mode = sm_mode = false;
        v_rcnt = v_row = 0; v_racc = 0; v_lr = 0;
        if (v_nof) {   // the engine runs all N elements on its own
          if (v_n == 0 || v_n > 65536 || (v_keep && (v_n & 3))) die("VEC no-FIFO N");
          for (uint32_t w = 0; w < v_n / 4; ++w) {
            const uint32_t x = next_word();
            for (int j = 0; j < 4; ++j) vec_last[4 * w + j] = (int8_t)(x >> (8 * j));
            if (v_keep) B_mem[w] = x;
          }
          if (v_n & 3) {
            const uint32_t x = next_word();
            for (uint32_t j = 0; j < (v_n & 3); ++j) vec_last[(v_n & ~3u) + j] = (int8_t)(x >> (8 * j));
          }
        } else if (v_keep) die("VEC keep needs no-FIFO");
        else if (wb_en && v_n > 0) {
          for (uint32_t w = 0; w < wb_row_words; ++w) wb_write_word(0, w, next_word());
          wb_en = false;
        }
        return 0;
      }
      if ((rs1 & 3) == 3) return (uint32_t)rsum_mem[rs2 & 255];   // READ_RSUM
      if ((rs1 & 3) == 2) { q_mode = sm_mode = false; return 0; }                                 // STOP
      return next_word();
    }
    default:
      return 0;
  }
}

namespace {
uint32_t next_word() {
      if (sm_mode) {
        uint32_t w = 0;
        const int ostep = sm_pad4 ? ((sm_L + 3) & ~3) : sm_L;
        const int rstep = sm_in_pad4 ? ((sm_L + 3) & ~3) : sm_L;
        for (int j = 0; j < 4 && sm_e < ostep * sm_rows; ++j, ++sm_e) {
          const int r = sm_e / ostep, c = sm_e % ostep;
          if (c >= sm_L) continue;
          const int idx = r * rstep + c;
          const int8_t x = (int8_t)(X_mem[idx >> 2] >> (8 * (idx & 3)));
          const uint64_t p = (uint64_t)sm_expT[(uint8_t)(sm_max[r] - x)] * sm_scale[r] + (1ull << 30);
          const uint32_t h = (uint32_t)(p >> 31);
          const uint32_t msk = (uint32_t)((1ull << sm_exp[r]) - 1);
          const uint32_t res = (h >> sm_exp[r]) + ((h & msk) > (msk >> 1) ? 1 : 0);
          int32_t o = (int32_t)res - 128;
          if (o > 127) o = 127;
          w |= (uint32_t)(uint8_t)o << (8 * j);
        }
        return w;
      }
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
        int32_t ta, tb;
        if (v_kind == 4) {   // LayerNorm tail: a = gamma[c], b = x, row r
          auto rq = [](int32_t v, const int32_t* p) {   // mult, shift, off, min, max
            int32_t o = tflite::MultiplyByQuantizedMultiplier(v, p[0], p[1]) + p[2];
            return (int8_t)(o < p[3] ? p[3] : (o > p[4] ? p[4] : o));
          };
          if (v_lr > 255 || v_pa > 511) die("LN index");
          if (ln_p[1] > 0 || ln_p[9] > 0 || ln_p[17] > 0) die("LN MUL left shift");
          const int8_t rs = (int8_t)(lnR[v_lr] >> 8), mn = (int8_t)lnR[v_lr];
          const int8_t g = rq((rs + ln_p[5]) * (a + ln_p[6]), ln_p);
          const int8_t xm = rq((b + ln_p[13]) * (g + ln_p[14]), ln_p + 8);
          const int8_t mm = rq((mn + ln_p[21]) * (g + ln_p[22]), ln_p + 16);
          const int8_t bb = rq(lnC[v_pa] - lnT[mm + 128], ln_p + 24);
          ta = vt1[xm + 128];
          tb = vt2[bb + 128];
        } else {
          ta = vt1[a + 128];
          tb = vt2[b + 128];
        }
        int32_t s;
        switch (v_kind == 4 ? 0 : v_kind) {
          case 0: s = ta + tb; break;
          case 1: s = ta - tb; break;
          case 2: s = ta * tb; break;
          default: s = (ta - tb) * (ta - tb); break;
        }
        int32_t o = tflite::MultiplyByQuantizedMultiplier(s, q_mult, q_shift) + q_off;
        if (o < q_min) o = q_min;
        if (o > q_max) o = q_max;
        w |= (uint32_t)(uint8_t)o << (8 * j);
        if (v_rlen) {
          v_racc += (int8_t)o;
          if (++v_rcnt == v_rlen) {
            if (v_row < 256) rsum_mem[v_row++] = v_racc;
            v_rcnt = 0; v_racc = 0;
          }
        }
        if (++v_ha == v_Ha) { v_ha = 0; if (++v_pa == v_Pa) { v_pa = 0; ++v_lr; } }
        if (++v_hb == v_Hb) { v_hb = 0; if (++v_pb == v_Pb) v_pb = 0; }
      }
      return w;
}
}  // namespace

void npu_model_report() {
  fprintf(stderr, "NPU ops: SMX=%llu ", n_ops[0]);
  fprintf(stderr, "LOAD_X=%llu LOAD_W=%llu RUN=%llu READ_C=%llu READ_Q=%llu SET=%llu VEC=%llu, RUN cycles=%llu\n",
          n_ops[1], n_ops[2], n_ops[3], n_ops[4], n_ops[5], n_ops[6], n_ops[7], run_cycles);
}

// Host checks: what the last no-FIFO VEC run produced, and B_mem.
const int8_t* npu_model_vec_last() { return vec_last; }
const uint32_t* npu_model_bmem() { return B_mem; }
