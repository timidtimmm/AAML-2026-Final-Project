// Verilator testbench: runs the real firmware (main.bin) on the real CPU RTL.
//   ./obj/Vsim_top <main.bin> [max_cycles] [keys]
// DDR = 256 MiB at 0x60000000 (preloaded with main.bin, like the JTAG upload),
// UART Lite at 0x40005000. Sends 'D' after the bootloader's "SYNC", then the
// characters of [keys] (default "t") each time a menu prompt "> " appears.
// Prints UART output, and on a stall (no instruction retired for a while)
// dumps the last retired PCs.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <deque>
#include <map>
#include <string>
#include <vector>

#include "Vsim_top.h"
#include "verilated.h"

static int lat_min = 6, lat_max = 6, gap_pct = 0, wlat = 0;
static uint32_t rng = 12345;
static uint32_t rnd() { rng = rng * 1103515245u + 12345u; return rng >> 8; }
static int pick_lat() { return lat_min + (lat_max > lat_min ? (int)(rnd() % (lat_max - lat_min + 1)) : 0); }
static bool gap() { return gap_pct > 0 && (int)(rnd() % 100) < gap_pct; }

static const uint32_t DDR_BASE = 0x60000000u;
static const uint32_t DDR_SIZE = 256u << 20;
static std::vector<uint8_t> ddr(DDR_SIZE, 0);
static long bad_access = 0;

static uint8_t* mem(uint32_t a) {
  if (a < DDR_BASE || a - DDR_BASE >= DDR_SIZE) {
    if (bad_access++ < 10) fprintf(stderr, "\n[sim] access outside DDR: 0x%08x\n", a);
    static uint8_t dummy[64];
    return dummy;
  }
  return &ddr[a - DDR_BASE];
}

// ---- generic AXI read slave (W = data width in 32-bit words) ----
struct ReadSlave {
  int W;
  int latency;
  bool busy = false;
  uint32_t addr = 0;
  int left = 0, wait = 0;
  explicit ReadSlave(int w, int lat) : W(w), latency(lat) {}
};

struct PendAr {
  uint32_t addr;
  int len;
  uint64_t due;   // first beat may be returned from this cycle on
};

struct PendW {
  uint32_t addr, strb;
  uint64_t due;
  uint8_t data[32];
};
static std::deque<PendW> dq;   // D-cache writes waiting for their response

struct WriteSlave {
  int W;
  bool busy = false, bpend = false;
  uint32_t addr = 0;
  int bwait = 0;   // cycles left before the write response (SIM_WLAT)
};

struct NpuAw {
  uint32_t addr;
  int left;
};
struct NpuPendB {
  uint64_t due;
};

int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: %s main.bin [max_cycles] [keys]\n", argv[0]);
    return 1;
  }
  // SIM_FILL=<seed>: fill DDR with pseudo-random bytes before loading main.bin,
  // like a real board after power-up or a previous run (catches code that
  // relies on uninitialised memory being 0, e.g. an un-cleared .sbss).
  if (getenv("SIM_FILL")) {
    uint32_t x = (uint32_t)atoi(getenv("SIM_FILL")) * 2654435761u + 1;
    for (size_t i = 0; i < ddr.size(); ++i) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; ddr[i] = (uint8_t)x; }
  }
  FILE* f = fopen(argv[1], "rb");
  if (!f) { perror(argv[1]); return 1; }
  size_t n = fread(ddr.data(), 1, DDR_SIZE, f);
  fclose(f);
  fprintf(stderr, "[sim] loaded %zu bytes\n", n);
  const uint64_t max_cycles = argc > 2 ? strtoull(argv[2], 0, 0) : 2000000000ull;
  std::string keys = argc > 3 ? argv[3] : "t";

  if (getenv("SIM_LAT_MIN")) lat_min = atoi(getenv("SIM_LAT_MIN"));
  if (getenv("SIM_LAT_MAX")) lat_max = atoi(getenv("SIM_LAT_MAX"));
  if (getenv("SIM_GAP")) gap_pct = atoi(getenv("SIM_GAP"));
  if (getenv("SIM_SEED")) rng = atoi(getenv("SIM_SEED"));
  // SIM_WLAT: cycles from the last write beat to the write response (DDR
  // write latency; 0 = immediate, the old behaviour)
  if (getenv("SIM_WLAT")) wlat = atoi(getenv("SIM_WLAT"));
  fprintf(stderr, "[sim] DDR latency %d..%d, write latency %d, rvalid gap %d%%\n", lat_min, lat_max, wlat, gap_pct);
  // Sampling profiler: SIM_PROF=<file from `nm -n -C --defined-only main.elf`>.
  // Samples the last retired PC every 16 cycles between "Running inference..."
  // and "Inference complete.", prints cycles per function, then stops.
  std::vector<std::pair<uint32_t, std::string>> syms;
  if (getenv("SIM_PROF")) {
    FILE* sf = fopen(getenv("SIM_PROF"), "r");
    char line[4096];
    while (sf && fgets(line, sizeof line, sf)) {
      unsigned a;
      char type;
      int off = 0;
      if (sscanf(line, "%x %c %n", &a, &type, &off) >= 2 && strchr("tTwW", type)) {
        std::string name(line + off);
        while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) name.pop_back();
        syms.push_back({a, name.substr(0, 110)});
      }
    }
    if (sf) fclose(sf);
    fprintf(stderr, "[sim] profiler: %zu symbols\n", syms.size());
  }
  std::map<std::string, uint64_t> prof;
  // SIM_PROF_FUNC=<substring>: also histogram individual PCs inside that function
  const char* prof_func = getenv("SIM_PROF_FUNC");
  std::map<uint32_t, uint64_t> prof_pc;
  bool prof_on = false;
  uint64_t npu_beats = 0, npu_busy = 0;
  size_t prof_scan = 0;
  Verilated::commandArgs(argc, argv);
  Vsim_top* t = new Vsim_top;

  ReadSlave ir(8, 6), dr(8, 6), nr(1, 6);
  // NPU reads: up to SIM_NPU_OST bursts may be accepted before their data
  // returns; their latencies overlap, data comes back in order.
  std::deque<PendAr> nq;
  const size_t npu_ost = getenv("SIM_NPU_OST") ? atoi(getenv("SIM_NPU_OST")) : 4;
  WriteSlave dw{8};
  std::deque<NpuAw> n_awq;
  std::deque<NpuPendB> n_bq;
  bool lw_b = false, lr_v = false;
  uint32_t lr_data = 0;
  std::deque<char> rx;
  // UART Lite TX: 16-entry FIFO drained at 115200 baud (65 MHz -> ~5642 cycles/char)
  int tx_fifo = 0;
  const int tx_cycles = getenv("SIM_UART_CYCLES") ? atoi(getenv("SIM_UART_CYCLES")) : 5642;
  int tx_timer = 0;
  std::string tx;
  bool sent_d = false;
  size_t prompt_seen = 0;

  // retired-PC ring for stall dumps
  const int RING = 64;
  uint32_t ring[RING];
  int ring_pos = 0;
  uint64_t last_retire = 0, retired = 0;
  uint32_t last_pc = 0;

  t->clk = 0;
  t->rst_n = 0;
  uint64_t cyc = 0;
  for (; cyc < max_cycles; ++cyc) {
    if (cyc == 20) t->rst_n = 1;

    // ---- drive slave outputs for this cycle ----
    // I-cache read
    t->i_arready = !ir.busy && !gap();
    const bool ig = gap(), dg = gap(), ng = gap();
    t->i_rvalid = ir.busy && ir.wait == 0 && !ig;
    if (t->i_rvalid) memcpy(t->i_rdata.data(), mem(ir.addr), 32);
    t->i_rlast = ir.left == 1;
    // D-cache read
    t->d_arready = !dr.busy && !gap();
    t->d_rvalid = dr.busy && dr.wait == 0 && !dg;
    if (t->d_rvalid) memcpy(t->d_rdata.data(), mem(dr.addr), 32);
    t->d_rlast = dr.left == 1;
    // D-cache write
    t->d_awready = !dw.busy && dq.size() < 8;
    t->d_wready = dw.busy && !gap();
    t->d_bvalid = !dq.empty() && dq.front().due <= cyc;
    // NPU read
    t->n_arready = (nq.size() + (nr.busy ? 1 : 0)) < npu_ost && !gap();
    t->n_rvalid = nr.busy && nr.wait == 0 && !ng;
    if (t->n_rvalid) memcpy(&t->n_rdata, mem(nr.addr), 4);
    t->n_rlast = nr.left == 1;
    // NPU write (supports up to 4 pipelined outstanding bursts)
    t->n_awready = ((n_awq.size() + n_bq.size()) < 4) && !gap();
    t->n_wready = !n_awq.empty() && !gap();
    t->n_bvalid = !n_bq.empty() && n_bq.front().due <= cyc;
    // AXI-lite
    t->m_awready = t->m_wready = 0;
    t->m_bvalid = lw_b;
    t->m_arready = !lr_v;
    t->m_rvalid = lr_v;
    t->m_rdata = lr_data;

    t->clk = 0;
    t->eval();
    // re-drive lite write ready (combinational on valid)
    t->m_awready = t->m_wready = (t->m_awvalid && t->m_wvalid && !lw_b);
    t->eval();

    // ---- sample handshakes (before the rising edge) ----
    const bool i_ar = t->i_arvalid && t->i_arready, i_r = t->i_rvalid && t->i_rready;
    const bool d_ar = t->d_arvalid && t->d_arready, d_r = t->d_rvalid && t->d_rready;
    const bool d_aw = t->d_awvalid && t->d_awready, d_w = t->d_wvalid && t->d_wready;
    const bool d_b = t->d_bvalid && t->d_bready;
    const bool n_ar = t->n_arvalid && t->n_arready, n_r = t->n_rvalid && t->n_rready;
    const bool n_aw = t->n_awvalid && t->n_awready, n_w = t->n_wvalid && t->n_wready;
    const bool n_b = t->n_bvalid && t->n_bready;
    const bool l_w = t->m_awvalid && t->m_wvalid && t->m_awready;
    const bool l_b = t->m_bvalid && t->m_bready;
    const bool l_ar = t->m_arvalid && t->m_arready, l_r = t->m_rvalid && t->m_rready;
    const uint32_t i_araddr = t->i_araddr, d_araddr = t->d_araddr, n_araddr = t->n_araddr;
    const int i_arlen = t->i_arlen, d_arlen = t->d_arlen, n_arlen = t->n_arlen;
    const uint32_t d_awaddr = t->d_awaddr, n_awaddr = t->n_awaddr;
    uint32_t d_wdata[8];
    memcpy(d_wdata, t->d_wdata.data(), 32);
    const uint32_t d_wstrb = t->d_wstrb, n_wdata = t->n_wdata, n_wstrb = t->n_wstrb;
    const int n_awlen = t->n_awlen;
    const bool d_wlast = t->d_wlast, n_wlast = t->n_wlast;
    const uint32_t m_awaddr = t->m_awaddr, m_wdata = t->m_wdata, m_araddr = t->m_araddr;
    const bool retire = t->dbg_ex_retire;
    const uint32_t ex_pc = t->dbg_ex_pc;

    t->clk = 1;
    t->eval();

    // ---- update slave state ----
    auto rd_update = [](ReadSlave& s, bool ar, bool r, uint32_t a, int len) {
      if (s.busy && s.wait > 0) s.wait--;
      if (r) {
        s.addr += 4 * s.W;
        if (--s.left == 0) s.busy = false;
      }
      if (ar) { s.busy = true; s.addr = a; s.left = len + 1; s.wait = pick_lat(); }
    };
    rd_update(ir, i_ar, i_r, i_araddr, i_arlen);
    rd_update(dr, d_ar, d_r, d_araddr, d_arlen);
    if (nr.busy && nr.wait > 0) nr.wait--;
    if (n_r) {
      nr.addr += 4;
      if (--nr.left == 0) nr.busy = false;
    }
    if (n_ar) nq.push_back({n_araddr, n_arlen + 1, cyc + 1 + (uint64_t)pick_lat()});
    if (!nr.busy && !nq.empty()) {
      const PendAr& pa = nq.front();
      nr.busy = true;
      nr.addr = pa.addr;
      nr.left = pa.len;
      nr.wait = pa.due > cyc + 1 ? (int)(pa.due - cyc - 1) : 0;
      nq.pop_front();
    }

    // D-cache writes: several may be outstanding; the data reaches memory
    // only when the write response is given (SIM_WLAT cycles after the last
    // beat), so a read of that line before then sees the old data, as it may
    // on the real interconnect.
    if (d_aw) { dw.busy = true; dw.addr = d_awaddr; }
    if (d_w) {
      PendW pw;
      pw.addr = dw.addr;
      memcpy(pw.data, (const uint8_t*)d_wdata, 32);
      pw.strb = d_wstrb;
      pw.due = cyc + 1 + wlat;
      dq.push_back(pw);
      dw.addr += 32;
      if (d_wlast) dw.busy = false;
    }
    if (d_b) {
      const PendW& pw = dq.front();
      uint8_t* p = mem(pw.addr);
      for (int b = 0; b < 32; ++b)
        if (pw.strb >> b & 1) p[b] = pw.data[b];
      dq.pop_front();
    }
    if (n_aw) n_awq.push_back({n_awaddr, n_awlen + 1});
    if (n_w) {
      if (n_awq.empty()) {
        fprintf(stderr, "\n[sim] ERROR: NPU AXI W without AW at cycle %llu\n", (unsigned long long)cyc);
        break;
      }
      NpuAw& cur = n_awq.front();
      uint8_t* np = mem(cur.addr);
      for (int b = 0; b < 4; ++b)
        if (n_wstrb >> b & 1) np[b] = (uint8_t)(n_wdata >> (8 * b));
      cur.addr += 4;
      cur.left--;
      if (n_wlast != (cur.left == 0)) {
        fprintf(stderr, "\n[sim] ERROR: NPU AXI WLAST mismatch (wlast=%d left=%d) at cycle %llu\n",
                n_wlast, cur.left, (unsigned long long)cyc);
        break;
      }
      if (n_wlast) {
        n_awq.pop_front();
        n_bq.push_back({cyc + 1 + (uint64_t)wlat});
      }
    }
    if (n_b && !n_bq.empty()) n_bq.pop_front();

    if (l_w) {
      if (m_awaddr == 0x40005004u && tx_fifo < 16) {
        tx_fifo++;
        const char c = (char)m_wdata;
        static bool line_start = true;
        if (line_start) fprintf(stdout, "[%10llu] ", (unsigned long long)cyc);
        tx.push_back(c);
        fputc(c, stdout);
        line_start = (c == '\n');
        fflush(stdout);
      }
      lw_b = true;
    }
    if (l_b) lw_b = false;
    if (l_ar) {
      lr_v = true;
      if (m_araddr == 0x40005008u) lr_data = (rx.empty() ? 0 : 1) | (tx_fifo >= 16 ? 8 : 0) | (tx_fifo == 0 ? 4 : 0);
      else if (m_araddr == 0x40005000u) {
        lr_data = rx.empty() ? 0 : (uint8_t)rx.front();
        if (!rx.empty()) rx.pop_front();
      } else lr_data = 0;
    }
    if (l_r) lr_v = false;

    if (tx_fifo > 0 && tx_cycles > 0 && ++tx_timer >= tx_cycles) { tx_fifo--; tx_timer = 0; }
    if (tx_cycles == 0) tx_fifo = 0;

    // ---- host side: bootloader / menu ----
    if (!sent_d && tx.find("SYNC") != std::string::npos) {
      rx.push_back('D');
      sent_d = true;
      fprintf(stderr, "\n[sim] cycle %llu: SYNC seen, sending 'D'\n", (unsigned long long)cyc);
    }
    const size_t p = tx.rfind("> ");
    if (p != std::string::npos && p + 2 == tx.size() && p != prompt_seen && !keys.empty()) {
      prompt_seen = p;
      rx.push_back(keys[0]);
      fprintf(stderr, "\n[sim] cycle %llu: prompt, sending '%c'\n", (unsigned long long)cyc, keys[0]);
      keys.erase(0, 1);
    }

    // ---- sampling profiler ----
    if (!syms.empty()) {
      if (!prof_on && tx.find("Running inference", prof_scan) != std::string::npos) {
        prof_on = true;
        prof_scan = tx.size();
      }
      if (prof_on) {   // NPU AXI read activity during the profiled inference
        if (n_r) ++npu_beats;
        if (nr.busy) ++npu_busy;
      }
      if (prof_on && (cyc & 15) == 0 && last_pc) {
        auto it = std::upper_bound(syms.begin(), syms.end(), std::make_pair(last_pc, std::string("\xff")));
        const std::string& fn = it == syms.begin() ? std::string("?") : std::prev(it)->second;
        prof[fn] += 16;
        if (prof_func && fn.find(prof_func) != std::string::npos) prof_pc[last_pc] += 16;
      }
      if (prof_on && tx.find("Inference complete", prof_scan) != std::string::npos) {
        std::vector<std::pair<uint64_t, std::string>> v;
        uint64_t total = 0;
        for (auto& kv : prof) { v.push_back({kv.second, kv.first}); total += kv.second; }
        std::sort(v.rbegin(), v.rend());
        fprintf(stderr, "\n[sim] ==== profile: %.1fM cycles ====\n", total / 1e6);
        fprintf(stderr, "[sim] NPU read: %.2fM beats, burst outstanding %.2fM cycles\n", npu_beats / 1e6, npu_busy / 1e6);
        for (size_t k = 0; k < v.size() && k < 45; ++k)
          fprintf(stderr, "%7.2fM %5.1f%%  %s\n", v[k].first / 1e6, 100.0 * v[k].first / total,
                  v[k].second.c_str());
        if (!prof_pc.empty()) {
          std::vector<std::pair<uint64_t, uint32_t>> pv;
          for (auto& kv : prof_pc) pv.push_back({kv.second, kv.first});
          std::sort(pv.rbegin(), pv.rend());
          fprintf(stderr, "[sim] ==== top PCs in %s ====\n", prof_func);
          for (size_t k = 0; k < pv.size() && k < 40; ++k)
            fprintf(stderr, "%7.2fM  %08x\n", pv[k].first / 1e6, pv[k].second);
        }
        break;
      }
    }

    // ---- retire trace / stall detection ----
    if (retire) {
      last_pc = ex_pc;
      ring[ring_pos++ % RING] = ex_pc;
      last_retire = cyc;
      retired++;
    }
    if (cyc > 100 && cyc - last_retire > 2000000) {
      fprintf(stderr, "\n[sim] STALL: nothing retired for 2M cycles (cycle %llu, retired %llu)\n",
              (unsigned long long)cyc, (unsigned long long)retired);
      fprintf(stderr, "[sim] last retired PCs (oldest first):\n");
      for (int k = 0; k < RING; ++k) fprintf(stderr, " %08x", ring[(ring_pos + k) % RING]);
      fprintf(stderr, "\n[sim] i_busy=%d d_rbusy=%d d_wbusy=%d n_rbusy=%d lite_b=%d lite_r=%d\n",
              ir.busy, dr.busy, dw.busy, nr.busy, lw_b, lr_v);
      break;
    }
    if ((cyc & ((1u << 24) - 1)) == 0 && cyc)
      fprintf(stderr, "\n[sim] cycle %lluM retired %lluM last pc %08x\n",
              (unsigned long long)(cyc >> 20), (unsigned long long)(retired >> 20), ex_pc);
  }
  fprintf(stderr, "\n[sim] end at cycle %llu, retired %llu, outside-DDR accesses %ld\n",
          (unsigned long long)cyc, (unsigned long long)retired, bad_access);
  delete t;
  return 0;
}
