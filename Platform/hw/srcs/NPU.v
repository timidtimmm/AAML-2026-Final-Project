`timescale 1ns / 1ps
// Final project NPU：INT8 GEMM（給 FullyConnected 和 BatchMatMul 用）
//
//   C[m][n] = Σ_k W[n][k] * X[m][k]      （W、X 都是 int8，C 是 int32，k 方向在記憶體裡連續）
//
// 硬體：16 條 lane，每條 lane 負責 W 的一列（一個輸出 channel n）。
//   每一拍：X 的一個 word（同一列 m 的 4 個 k）廣播給 16 條 lane，
//           每條 lane 拿自己 W 的一個 word（同樣 4 個 k）做 4 個乘加 → 一拍 64 個 MAC。
//   X 整個（M 列 × Kw word）先放進 X_mem；W 一次放 16 列進 W_mem；算完 C 留在 NPU 裡，CPU 用 READ_C 讀。
//   CPU 讀進來的 X、W 都由 NPU 自己用 AXI burst 從 DDR 讀（CPU 先用 CBO 把 dirty 的 cache line 寫回）。
//
// CPU 指令（CUSTOM-0，funct3 決定功能；CPU 會停在 EX 等 NPU_done）：
// W_mem、C_mem 各有 2 個 bank（雙緩衝）：LOAD_W、RUN 不用等做完就回 done，在背景跑，
// CPU 這段時間可以讀上一塊的結果。用到還在忙的資源的指令，NPU 會先不收（CPU 照樣停在 EX 等），
// 所以只用 bank 0 的舊寫法（LOAD_W → RUN → READ_C → QSTART）結果完全一樣。
//
//   funct3 = 1  LOAD_X：rs1 = X 位址（4 byte 對齊），rs2 = word 數         → X_mem[0 .. rs2-1]（做完才回 done）
//   funct3 = 2  LOAD_W：rs1 = W 位址（4 byte 對齊），rs2[15:0] = Kw（每列幾個 word），
//                       rs2[20:16] = lane 數（1..16），rs2[24] = W bank       → 第 i 個 word 放 lane i/Kw、第 i%Kw 格
//                       （非同步：馬上回 done，在背景讀）
//                       rs2[31] = 1（gather，FC 跳欄用，見 ①b）：rs1 = 轉置過的權重 WT + n0（WT[k] 每列 512 byte），
//                       只讀 bitmap 標為 1 的 k；rs2[9:0] = 每塊幾對 word（= ceil(K'/8)），rs2[23:16] = 每個 k 讀幾個 word
//                       （= 6 * 塊數，最後一塊可以少），rs2[24] = W bank。第 i 個留下的 k 放第 i 欄，第 t 塊從第 t * rs2[9:0] 對開始
//   funct3 = 3  RUN   ：rs1[8:0] = M（列數），rs1[16] = 多算一列「全 1」（得到每條 lane 的 ΣW），rs2 = Kw（必須是偶數：
//                       一拍算一對 word = 8 個 k）
//                       12/16 起：Kw ≥ 4 時一拍算兩列（第 m、m+1 列共用同一對 W word），每條 lane 8 個 DSP48E1、
//                       每個 DSP 算 2 個 int8 乘法 → 16 lane × 16 = 256 MAC/拍；Kw = 2 時一拍一列。指令的意思不變。
//                       rs1[17] = 1：W 全部當成 1 → C[lane][m] = Σ_k X[m][k]（X 每列的總和）
//                       rs1[18] = 讀哪個 W bank，rs1[19] = 寫哪個 C bank，rs2[23:16] = W bank 裡從第幾對 word 開始
//                       → C[lane][m]，m = 0..M-1；若 rs1[16] = 1，C[lane][M] = Σ_k W[lane][k]（M + 全 1 列 ≤ 256）
//                       （非同步：馬上回 done；那個 W bank 載完才開始算）
//   funct3 = 4  READ_C：rs1[8:0] = m，rs1[9] = C bank，rs2 = lane → 回傳 C[lane][m]
//   funct3 = 5  QSTART：rs1[8:0] = 列數 M，rs1[9] = C bank，rs2 = 每列幾組 G（1..4）→ 開始依序（m = 0..M-1、g = 0..G-1）算
//                       lane 4g..4g+3 在第 m 列 requant 後的 4 個 int8（lane 4g 在 [7:0]），放進 VEC 的 FIFO；
//                       CPU 用 VEC READ 一格一格拿，用完 VEC STOP。每個值：
//                       v = C[lane][m] + chan[lane] + (row_en ? row[m] : 0)
//                       out = clamp(MBQM(v, mult, shift) + out_off, act_min, act_max)
//                       MBQM 和 TFLM（gemmlowp 兩次 rounding）完全一樣
//   funct3 = 6  SET   ：rs1[15:12] = 0 → chan[rs1[3:0]] = rs2
//                       rs1[15:12] = 1 → row[rs1[8:0]] = rs2
//                       rs1[15:12] = 2 → 參數 rs1[2:0]：0 mult、1 shift、2 out_off、3 act_min、4 act_max、5 row_en
//                       rs1[15:12] = 3 → vt1[rs1[7:0]] = rs2（VEC 的 a 表）
//                       rs1[15:12] = 4 → vt2[rs1[7:0]] = rs2（VEC 的 b 表）
//                       rs1[15:12] = 5 → VEC parameter rs1[2:0]: 0 kind (0 add, 1 sub, 2 mul, 3 squared diff, 4 LayerNorm tail), 1 Ha, 2 Pa,
//                                        3 Hb, 4 Pb, 5 row length R (0 = no row sums),
//                                        6 mode rs2[0] = no-FIFO (results skip the FIFO; the engine stops after N elements),
//                                               rs2[1] = keep (result words go to B_mem[0..] in order; needs no-FIFO), 7 N
//                       rs1[15:12] = 6 → LayerNorm parameter rs1[4:0] (see ⑥)
//                       rs1[15:12] = 7 → lnT[rs1[7:0]] = rs2 (table of the SUB's second input in ⑥)
//                       rs1[15:12] = 8 → lnC[rs1[8:0]] = rs2 (per-column constant in ⑥)
//                       rs1[15:12] = 9 → lnR[rs1[7:0]] = rs2[15:0] (per-row {rsqrt, mean} in ⑥)
//                       rs1[15:12] = 12 → rs1[6] = 0: column bitmap word rs1[5:0] = rs2 (bit k = column k is kept, see ①b);
//                                         rs1[6] = 1: words per X row - 1 (compacting LOAD_X)
//   funct3 = 7  VEC   ：rs1[1:0] = 0 → START：從第 0 個元素開始，引擎每拍算一個元素，結果放進 16 個 word 的 FIFO
//                       rs1[1:0] = 1 → READ ：從 FIFO 拿下 4 個結果（4 個 int8，第一個在 [7:0]）
//                       rs1[1:0] = 2 → STOP ：停下引擎、等管線清空（之後才能用其他指令）
//                       rs1[1:0] = 3 → READ_RSUM：rs2 = 列 r → 回傳上一次 VEC 第 r 列（每 R 個結果一列）int8 結果的總和
//                                     （r < 256；START 之後重新開始算，STOP 之後才完整）
//                       第 e 個元素：a = A[(e / Ha) % Pa]、b = B[(e / Hb) % Pb]（A 在 X_mem、B 在 B_mem，int8）
//                       ta = vt1[a]、tb = vt2[b]；s = ta+tb / ta-tb / ta*tb / (ta-tb)^2
//                       out = clamp(MBQM(s, mult, shift) + out_off, act_min, act_max)（和 READ_Q 同一套參數）
//   LOAD_X 的 rs2[31] = 1：讀進 B_mem（VEC 的 b，最多 16384 word）
//   LOAD_X 的 rs2[29] = 1：每列只留下 bitmap 標為 1 的欄（見 ①b）
//   READ_C 的 rs1[10] = 1、rs2 = 31：上一次 QSTART 每條 lane 有沒有輸出過 -128 以外的值（bit l = lane l）
//   funct3 = 0  SMX（int8 softmax，資料是 X_mem 裡從 byte 0 開始、連續的 rows 列 × 每列 L 個 int8）
//                       rs1[31:28] = 1 START_A：rs1[8:0] = L（1..511），rs2[10:0] = rows（1..1024）
//                                    → 背景跑 pass A：每列先找 max，再算 sum = Σ accT[max - x]
//                       rs1[31:28] = 2 READ_SUM：rs2 = 列 r → 等第 r 列算完，回傳 sum
//                       rs1[31:28] = 3 SET_ROW：rs1[9:0] = 列 r，rs1[20:16] = exponent，rs2 = scale
//                       rs1[31:28] = 4 START_B：pass B，依序算每個元素
//                                    out = clamp(RDBP((scale * expT[max - x] + 2^30) >> 31, exponent) - 128)
//                                    結果 4 個一組放進 FIFO，CPU 用 VEC READ 拿、VEC STOP 結束
//                                    rs1[0] = 1：每列補到 4 的倍數；補的 byte 是 0，rs1[1] = 1 時是 -128（softmax 輸出的 zero point）
//                       rs1[31:28] = 5 SET_TAB：rs1[8] = 0 → expT[rs1[7:0]] = rs2；1 → accT[rs1[7:0]] = rs2
//                       和 TFLM 的 int8 softmax（gemmlowp）逐位元相同：表格由 CPU 用原本的公式算好，
//                       d = max - x 超出有效範圍的格子填 0（sum 不加、輸出 -128）
//   其他 funct3：直接回 done
//
// 容量：X_mem 32768 word（M*Kw ≤ 32768；VEC、SMX 的 A ≤ 128 KiB），
//       W_mem 每條 lane 2 bank × 512 word（Kw ≤ 512，K ≤ 2048），C 每條 lane 2 bank × 256 格（M+1 ≤ 256）

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output     [31:0] NPU_out,
    input             NPU_start,
    output            NPU_done,

    input [ 3:0] funct3_i,
    input [31:0] funct7_i,

    // AXI4 Master Interface (M_AXI) //
    // AW Channel
    //output  [3:0] M_AXI_AWID,
    output reg [31:0] M_AXI_AWADDR,
    output [7:0] M_AXI_AWLEN,
    output [2:0] M_AXI_AWSIZE,
    output [1:0] M_AXI_AWBURST,
    output M_AXI_AWLOCK,
    output [3:0] M_AXI_AWCACHE,
    output [2:0] M_AXI_AWPROT,
    output [3:0] M_AXI_AWQOS,
    output [15:0] M_AXI_AWUSER,
    output reg M_AXI_AWVALID,
    input M_AXI_AWREADY,
    // W Channel
    output reg [31:0] M_AXI_WDATA,
    output [3:0] M_AXI_WSTRB,
    output reg M_AXI_WLAST,
    output reg M_AXI_WVALID,
    input M_AXI_WREADY,

    // B Channel
    //input [3:0] M_AXI_BID,
    input [1:0] M_AXI_BRESP,
    //input [15:0] M_AXI_BUSER,
    input M_AXI_BVALID,
    output M_AXI_BREADY,

    // AR Channel
    //output  [3:0] M_AXI_ARID,
    output reg [31:0] M_AXI_ARADDR,
    output [7:0] M_AXI_ARLEN,
    output [2:0] M_AXI_ARSIZE,
    output [1:0] M_AXI_ARBURST,
    output M_AXI_ARLOCK,
    output [3:0] M_AXI_ARCACHE,
    output [2:0] M_AXI_ARPROT,
    output [3:0] M_AXI_ARQOS,
    output [15:0] M_AXI_ARUSER,
    output reg M_AXI_ARVALID,
    input M_AXI_ARREADY,

    // R Channel
    input [3:0] M_AXI_RID,
    input [31:0] M_AXI_RDATA,
    input [1:0] M_AXI_RRESP,
    input M_AXI_RLAST,
    input M_AXI_RVALID,
    output M_AXI_RREADY
);
    // ---- AXI4 Writeback parameters & fixed signals ----
    localparam WB_IDLE = 2'd0, WB_AW = 2'd1, WB_W = 2'd2;
    reg [1:0]  wb_state;
    reg        wb_en, wb_active;
    reg [31:0] wb_addr, wb_cur_addr, wb_row_base;
    reg [15:0] wb_stride;
    reg [16:0] wb_row_words, wb_rleft;
    reg [9:0]  wb_rows, wb_rows_left;
    reg [4:0]  wb_beats, wb_bleft, wb_plan_r;
    reg        wb_plan_vld;
    reg [2:0]  wb_ost;

    wire       wb_busy     = wb_active || (wb_state != WB_IDLE) || (wb_ost != 3'd0);
    wire [8:0] wb_to_1k    = 9'd256 - {1'b0, wb_cur_addr[9:2]};
    wire [4:0] wb_cap_1k   = (wb_to_1k > 9'd16) ? 5'd16 : wb_to_1k[4:0];
    wire [4:0] wb_cap_row  = (wb_rleft > 17'd16) ? 5'd16 : wb_rleft[4:0];
    wire [4:0] wb_plan     = (wb_cap_row < wb_cap_1k) ? wb_cap_row : wb_cap_1k;
    wire [4:0] wb_awlen_m1 = wb_beats - 5'd1;

    assign M_AXI_AWLEN   = {4'd0, wb_awlen_m1[3:0]};
    assign M_AXI_AWSIZE  = 3'b010;
    assign M_AXI_AWBURST = 2'b01;
    assign M_AXI_AWLOCK  = 1'b0;
    assign M_AXI_AWCACHE = 4'b0011;
    assign M_AXI_AWPROT  = 3'b000;
    assign M_AXI_AWQOS   = 4'b0000;
    assign M_AXI_AWUSER  = 16'h0000;
    assign M_AXI_WSTRB   = 4'b1111;
    assign M_AXI_BREADY  = 1'b1;

    assign M_AXI_ARSIZE  = 3'b010;     // 一個 beat 4 bytes
    assign M_AXI_ARBURST = 2'b01;      // INCR
    assign M_AXI_ARLOCK  = 1'b0;
    assign M_AXI_ARCACHE = 4'b0011;
    assign M_AXI_ARPROT  = 3'b000;
    assign M_AXI_ARQOS   = 4'b0000;
    assign M_AXI_ARUSER  = 16'h0000;

    localparam LANES = 24;

    localparam F3_LOAD_X = 3'd1;
    localparam F3_LOAD_W = 3'd2;
    localparam F3_RUN    = 3'd3;
    localparam F3_READ_C = 3'd4;
    localparam F3_READ_Q = 3'd5;
    localparam F3_SET    = 3'd6;
    localparam F3_VEC    = 3'd7;
    localparam F3_SMX    = 3'd0;

    // 主狀態機只處理 CPU 指令；AXI 讀（loader）和 RUN 各有自己的狀態機（下面）
    localparam S_IDLE   = 5'd0;
    localparam S_RC1    = 4'd7;   // READ_C：C_mem 讀出中
    localparam S_RC2    = 4'd8;   // READ_C：選 lane
    localparam S_RC1B   = 5'd25;  // READ_C: 4x6 group mux pipeline stage
    localparam S_RC1A   = 5'd26;  // READ_C: extra flop isolating C_mem BRAM from rc_grp mux
    localparam S_DONE   = 4'd9;
    localparam S_Q1     = 4'd10;  // READ_Q：C_mem / row 讀出中
    localparam S_Q2     = 4'd11;  // v = C + chan + row，左移
    localparam S_Q3     = 4'd12;  // 32x32 乘法
    localparam S_Q4     = 4'd13;  // 乘法管線
    localparam S_Q5     = 4'd14;  // 取高位、RoundingDivideByPOT
    localparam S_Q6     = 4'd15;  // + out_off、clamp、打包
    localparam S_VPOP   = 5'd16;  // VEC READ：等 FIFO 有東西
    localparam S_VDRAIN = 5'd17;  // VEC STOP：等管線清空
    localparam S_SMRD1  = 5'd18;  // SMX READ_SUM：等第 r 列算完
    localparam S_SMRD2  = 5'd19;  // SMX READ_SUM：sum_mem 讀出
    localparam S_LDWAIT = 5'd20;  // LOAD_X：等 loader 讀完
    localparam S_VSTART    = 5'd21;  // VEC START: registered init off state
    localparam S_SMSTART_A = 5'd22;  // SMX START_A: registered init off state
    localparam S_SMSTART_B = 5'd23;  // SMX START_B: registered init off state
    localparam S_QSTART    = 5'd24;  // F3_READ_Q (QSTART): registered init off npu_cmd

    reg [4:0]  state;
    reg [9:0]  q_cmd_rs1;
    reg [2:0]  q_cmd_rs2;
    reg [31:0] npu_out_r;
    reg        npu_done_r;

    // ===================== ① AXI burst 讀（LOAD_X / LOAD_W 共用）=====================
    reg        to_X;          // 讀進來的放 X_mem（1）還是 W_mem（0）
    reg        to_B;          // LOAD_X 的目的地改成 B_mem（VEC 的 b）
    reg [16:0] rd_left;       // 還要讀幾個 word（最多 65536）
    reg [8:0]  burst_beats;   // 這次 burst 讀幾個（1～256）

    // 到下一個 1KB 邊界還剩幾個 word（1～256）→ burst 不會跨 4KB
    wire [8:0] beats_to_1k = 9'd256 - M_AXI_ARADDR[9:2];
    wire [8:0] plan_beats  = (rd_left < beats_to_1k) ? rd_left[8:0] : beats_to_1k;

    assign M_AXI_ARLEN  = burst_beats - 1'b1;

    // loader 自己一個狀態機：LOAD_W 不用等它（在背景讀進另一個 W bank），LOAD_X 會等它讀完
    localparam LD_IDLE = 3'd0;
    localparam LD_PREP = 3'd1;   // 算這次 burst 讀幾個
    localparam LD_AR   = 3'd2;
    localparam LD_WMUL = 3'd3;   // 1-cycle registered load_w_words multiply
    localparam LD_NEXT = 3'd4;   // 還要再讀一段嗎？
    localparam LD_GLD  = 3'd5;   // gather: fetch the first bitmap nibble
    localparam LD_GAR  = 3'd6;   // gather: one burst per kept column
    localparam LD_GEND = 3'd7;   // gather: wait for the last burst
    reg [2:0]  ld_state;
    // Read data may still be arriving after the last burst address is sent.
    reg [16:0] r_left;        // words still to receive
    reg        r_busy;        // r_left != 0
    reg [1:0]  ld_ost;        // bursts requested but not finished
    (* keep = "true" *) reg        ww_en_0, ww_en_1, ww_en_2, ww_en_3, ww_en_4, ww_en_5;
    (* keep = "true" *) reg        ww_wb_0, ww_wb_1, ww_wb_2, ww_wb_3, ww_wb_4, ww_wb_5;
    (* keep = "true" *) reg [4:0]  ww_lane_0, ww_lane_1, ww_lane_2, ww_lane_3, ww_lane_4, ww_lane_5;
    (* keep = "true" *) reg [8:0]  ww_row_0, ww_row_1, ww_row_2, ww_row_3, ww_row_4, ww_row_5;
    (* keep = "true" *) reg [31:0] ww_data_0, ww_data_1, ww_data_2, ww_data_3, ww_data_4, ww_data_5;
    (* keep = "true" *) reg        ww_gm_0, ww_gm_1, ww_gm_2, ww_gm_3, ww_gm_4, ww_gm_5;   // gather: lanes 4g..4g+3 take one byte each
    (* keep = "true" *) reg [7:0]  ww_be_0, ww_be_1, ww_be_2, ww_be_3, ww_be_4, ww_be_5;   // byte enables of the word pair {W_hi, W_lo}
    reg        xw_en;
    reg [15:0] xw_idx;
    reg [31:0] xw_data;
    wire       ld_busy = (ld_state != LD_IDLE) || r_busy || ww_en_0 || xw_en;
    reg        ld_wb;         // LOAD_W 寫進哪一個 W bank
    reg [9:0]  ld_Kw;         // LOAD_W：每條 lane 幾個 word
    reg [4:0]  ld_lanes;      // LOAD_W：幾條 lane

    // ===================== ①b Column skip (FC whose input is mostly the zero point) =====================
    // A column k of X that equals the input zero point in every row adds nothing to any
    // sum_k W[n][k] * (X[m][k] - zp), so neither X[.][k] nor W[.][k] is needed. The CPU sets one bit
    // per column that has to stay (K' of them). Then
    //   LOAD_X (rs2[29]) reads whole rows but stores only those columns, packed; each row is padded with
    //     -128 (the zero point) to a word pair, so whatever W holds in the padded columns cancels out;
    //   LOAD_W (rs2[31]) reads, from a copy of the weights stored column by column (WT[k][n], 512 bytes
    //     per k), one short burst per kept column.
    (* ram_style = "distributed" *) reg [31:0] bm [0:63];
    reg        bm_we;
    reg [6:0]  bm_wa;
    reg [31:0] bm_wd;
    reg [8:0]  bm_i;              // nibble being looked up: word of the X row, or the scan position of a gather
    wire [31:0] bm_w   = bm[bm_i[8:3]];
    wire [3:0]  bm_nib = bm_w[{bm_i[2:0], 2'b00} +: 4];
    reg [8:0]  xc_last;           // words per X row - 1
    reg        ld_g;              // this LOAD_W is a gather
    reg        xc_on;             // this LOAD_X packs columns
    reg        ld_hold;           // ld_g || xc_on: r_busy is not cleared by r_left
    // gather
    reg [31:0] g_base;
    reg [7:0]  g_nw;              // words per column
    reg [3:0]  g_nib;             // columns of the current nibble still to request
    reg [8:0]  g_k;               // its index (k = 4 * g_k + bit)
    reg        g_lastnib;
    reg [3:0]  g_ost;             // bursts requested but not finished
    reg [10:0] g_i;               // receive side: how many columns are complete
    reg [7:0]  g_tb;              // receive side: first word pair of the current tile
    wire [1:0] g_bit  = g_nib[0] ? 2'd0 : g_nib[1] ? 2'd1 : g_nib[2] ? 2'd2 : 2'd3;
    wire [7:0] g_pair = g_tb + g_i[10:3];
    // packing LOAD_X: p0 = beat and its bits, p1 = kept bytes moved together, then a 3-byte carry-over
    reg [1:0]  xs_cnt;            // RREADY held low between rows while the padding is written
    reg        xs_ok;
    reg        p0_v, p0_l, p1_v, p1_l, fl1, fl2, fl3, fl4;
    reg [31:0] p0_d, p1_d;
    reg [3:0]  p0_m;
    reg [2:0]  p1_n;
    reg [23:0] pk_b;
    reg [1:0]  pk_n;
    reg        pk_odd;            // words written so far in this row are odd
    reg        pk_we;
    reg [31:0] pk_d;
    wire [2:0]  pk_tn = {1'b0, pk_n} + p1_n;
    wire [55:0] pk_mg = {32'd0, pk_b} | ({24'd0, p1_d} << {pk_n, 3'b000});
    function [34:0] squeeze(input [31:0] d, input [3:0] m);   // {count, kept bytes from the low end, 0 above}
        case (m)
            4'b0000: squeeze = {3'd0, 32'd0};
            4'b0001: squeeze = {3'd1, 24'd0, d[7:0]};
            4'b0010: squeeze = {3'd1, 24'd0, d[15:8]};
            4'b0011: squeeze = {3'd2, 16'd0, d[15:0]};
            4'b0100: squeeze = {3'd1, 24'd0, d[23:16]};
            4'b0101: squeeze = {3'd2, 16'd0, d[23:16], d[7:0]};
            4'b0110: squeeze = {3'd2, 16'd0, d[23:8]};
            4'b0111: squeeze = {3'd3, 8'd0, d[23:0]};
            4'b1000: squeeze = {3'd1, 24'd0, d[31:24]};
            4'b1001: squeeze = {3'd2, 16'd0, d[31:24], d[7:0]};
            4'b1010: squeeze = {3'd2, 16'd0, d[31:24], d[15:8]};
            4'b1011: squeeze = {3'd3, 8'd0, d[31:24], d[15:0]};
            4'b1100: squeeze = {3'd2, 16'd0, d[31:16]};
            4'b1101: squeeze = {3'd3, 8'd0, d[31:16], d[7:0]};
            4'b1110: squeeze = {3'd3, 8'd0, d[31:8]};
            default: squeeze = {3'd4, d};
        endcase
    endfunction
    assign M_AXI_RREADY = r_busy && xs_ok;

    // X 寫入位置
    reg [15:0] x_widx, x_widx_m2;
    reg        x_widx_ge2;
    // W 寫入位置：第幾條 lane、第幾格
    reg [4:0]  w_lane;
    reg [8:0]  w_row;
    reg [9:0]  Kw_r;          // RUN：每列幾個 word（1..512）

    // ===================== ② 計算（RUN）=====================
    reg [8:0]  M_r;           // 要算幾列（含全 1 那列）
    reg        ones_r;        // 最後一列是全 1
    reg        onesw_r;       // W 當成全 1（算 X 每列的總和）
    reg [8:0]  run_m;         // 目前送的是第幾列
    reg [8:0]  run_q;         // 這列的第幾個 word
    (* keep = "true", equivalent_register_removal = "no" *) reg [7:0] run_q_0, run_q_1, run_q_2, run_q_3, run_q_4, run_q_5;
    reg [15:0] run_xa;        // X_mem 位址（= m*Kw + q，照順序 +1）
    // RUN 自己一個狀態機：CPU 下完 RUN 就繼續（例如讀上一塊的結果），NPU 在背景算
    localparam RS_IDLE  = 2'd0;
    localparam RS_RUN   = 2'd1;   // 每拍送一組 X/W 位址進管線
    localparam RS_DRAIN = 2'd2;   // 等管線最後一組寫進 C
    reg [1:0]  rs_state;
    reg        run_pend;      // RUN 收下了，等它要用的 W bank 載完
    wire       run_busy = (rs_state != RS_IDLE) || run_pend;
    reg        run_wb;        // RUN 讀哪個 W bank
    reg [7:0]  run_base;      // first word pair of W to use
    reg        run_cb;        // RUN 寫哪個 C bank

    // 管線的「標籤」：跟著資料往下走，告訴後面這拍的資料是什麼
    //   v：有效   f：這列第一個 word（acc 從 0 開始）   l：這列最後一個 word（要寫 C）
    //   one：這列是全 1 列     m：第幾列
    //   （12/16 起一次送兩列：a = 第 m 列（X 的 B port），b = 第 m+1 列（X 的 A port），見 DSP 說明）
    //   oa / ob：a / b 是全 1 列　　vb：b 這列存在（要寫 C）
    reg        v1, v2, v3, v4, v5, v6, v7, v8, v9;
    (* equivalent_register_removal = "no" *) reg [11:0] v7_g, v8_g;
    reg        f1, f2, f3, f4, f5, f6, f7;
    reg        l1, l2, l3, l4, l5, l6, l7, l8, l9;
    (* keep = "true", equivalent_register_removal = "no" *) reg [11:0] l8_g_arr;
    reg        oa1, oa2, ob1;
    (* max_fanout = 32 *) reg ob2;
    reg        vb1, vb2, vb3, vb4, vb5, vb6, vb7, vb8, vb9;
    reg [8:0]  m1, m2, m3, m4, m5, m6, m7, m8, m9;
    reg [3:0]  drain_cnt;
    reg        dual_r;        // 這次 RUN 一次算兩列（Kw_r ≥ 2 才用：兩列的 C 要分兩拍寫）
    reg [15:0] run_inc;       // 一列（或一對列）做完時位址要加多少：dual ? Kw + 2 : 2（word）
    reg [8:0]  Kw_m1_r;       // pre-registered Kw_r - 1
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [31:0] binit_g [0:5];  // b 列累加器的起始值：扣掉 DSP 加的偏移 BETA（每拍 4 個），4 lanes/copy

    // ===================== ③ READ_C / READ_Q =====================
    reg [8:0]  rc_m;
    reg [4:0]  rc_lane;
    reg        rc_b;          // READ_C / QSTART 讀哪個 C bank
    reg        rc_csum;       // READ_C rs1[10]: return accumulated QSTART lane sum
    reg [31:0] rc_grp [0:3];  // 4x6 pre-muxed READ_C lane groups

    // ---- 指令互鎖：用到忙碌中資源的指令先不收（CPU 本來就停在 EX 等 done，運算元也一直保持著）----
    //   LOAD_X、VEC START、SMX START_A / START_B：loader 和 RUN 都要閒著（會用到 X_mem / run_xa）
    //   LOAD_W：loader 閒著，而且不能寫正在被 RUN（或等著 RUN）用的 W bank
    //   RUN：前一個 RUN 做完
    //   READ_C、QSTART：要讀的 C bank 沒有 RUN 正在寫
    reg        cmd_pend;
    wire [2:0] cf3 = funct3_i[2:0];
    wire       quiet = !ld_busy && !run_busy;
    wire       q_busy = q_active || qv1 || qv2 || qv3 || qv4 || qv5 || qv6 || qv7 || qv8 || qv9 || qv10 || qv11;
    wire       cmd_ok = (cf3 == F3_LOAD_X) ? (quiet && !wb_busy) :
                        (cf3 == F3_LOAD_W) ? (!ld_busy && !(run_busy && run_wb == rs2_i[24])) :
                        (cf3 == F3_RUN)    ? !run_busy :
                        (cf3 == F3_READ_C) ? (rs1_i[10] ? !q_busy : !(run_busy && run_cb == rs1_i[9])) :
                        (cf3 == F3_READ_Q) ? (!(run_busy && run_cb == rs1_i[9]) && !wb_busy && !q_busy) :
                        // VEC START: loader may be streaming a into X_mem; block if WB is still busy.
                        (cf3 == F3_VEC)    ? (funct7_i[0] || rs1_i[1:0] != 2'd0 || (!run_busy && !wb_busy && (!ld_busy || (to_X && !to_B)))) :
                        (cf3 == F3_SMX)    ? ((rs1_i[31:28] == 4'd1) ? (!run_busy && !wb_busy && (!ld_busy || (to_X && !to_B))) :
                                              (rs1_i[31:28] != 4'd4 || (quiet && !wb_busy))) :
                        1'b1;
    wire       npu_cmd    = (state == S_IDLE) && (NPU_start || cmd_pend) && cmd_ok;
    wire       set_cmd    = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_SET);
    wire       sm_set_cmd = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_SMX);
    wire       load_x_cmd = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_LOAD_X) && quiet && !wb_busy;
    wire       run_cmd        = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_RUN) && !run_busy;
    wire       vread_slow_cmd = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_VEC) && !funct7_i[0] && (rs1_i[1:0] == 2'd1) && vf_ne_r;
    wire       rsum_cmd       = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_VEC) && !funct7_i[0] && (rs1_i[1:0] == 2'd3);
    (* max_fanout = 32 *) wire set_chan_en = set_cmd && (rs1_i[15:12] == 4'd0);

    // ---- requant 參數（SET 設定）----
    reg signed [31:0] chan [0:LANES-1];   // 每條 lane 的常數：bias + x_off*ΣW + K*w_off*x_off
    reg signed [31:0] q_mult;
    reg        [4:0]  q_left, q_right;    // shift > 0 → 左移；否則右移 -shift
    reg signed [31:0] q_off, q_min, q_max;
    reg               row_en;
    reg        [31:0] row_mem [0:511];    // 每列的常數：w_off*ΣX[m]
    reg signed [31:0] row_q;
    wire row_we = set_cmd && (rs1_i[15:12] == 4'd1);
    always @(posedge clk) begin
        if (row_we) row_mem[rs1_i[8:0]] <= rs2_i;
        row_q <= row_mem[rc_m];
    end

    // QSTART 的串流引擎：依序 (m, g) 每拍送一組，管線後推進 FIFO (可選 256-entry 輸出 LUT 與 lane 總和)
    reg               q_active;
    reg [8:0]         q_rows, q_m;
    reg [2:0]         q_groups, q_g;
    reg               qv1, qv2, qv3, qv4, qv5, qv6, qv7, qv8, qv9, qv10, qv11;
    (* max_fanout = 8, equivalent_register_removal = "no" *) reg qv4_a0_lo, qv4_a0_hi, qv4_a1_lo, qv4_a1_hi;
    (* max_fanout = 8 *) reg [2:0] qg1;
    reg [2:0]         qg2, qg3, qg4, qg5, qg6, qg7, qg8, qg9, qg10, qg11;
    reg               q_lut_en;
    reg [7:0]         qlut0 [0:255], qlut1 [0:255], qlut2 [0:255], qlut3 [0:255];
    reg [31:0]        q_word_lut;
    reg signed [16:0] q_csum [0:LANES-1];
    reg [LANES-1:0]   q_alive;    // lane l has produced something other than -128 since QSTART
    reg signed [31:0] q_c [0:3];
    reg signed [31:0] q_ch [0:3];
    reg signed [31:0] qsum [0:3];
    reg signed [31:0] qa [0:3];   // qsum << left
    wire signed [31:0] qph [0:3]; // (a*b + 2^30) >>> 31 from npu_mul32_qph
    wire signed [31:0] qpc [0:3]; // qph >>> (shift & ~3), with qpg / qps: top bit and OR of the rest of what was shifted out
    wire        [3:0]  qpg, qps;
    // RoundingDivideByPOT(qph, shift), finished from the coarse-shifted value: f = shift & 3
    function signed [31:0] rdbp_fine(input signed [31:0] h, input g, input st, input [1:0] f);
        reg rb, low;
        reg signed [31:0] v;
        begin
            rb  = (f == 2'd0) ? g  : (f == 2'd1) ? h[0] : (f == 2'd2) ? h[1] : h[2];
            low = (f == 2'd0) ? st : (g | st | (f[1] & h[0]) | ((f == 2'd3) & h[1]));
            v   = h >>> f;     // on its own line: next to an unsigned operand, >>> would shift in zeros
            rdbp_fine = v + {31'd0, rb & (~h[31] | low)};
        end
    endfunction
    reg signed [31:0] qr [0:3];   // RoundingDivideByPOT 之後
    wire [31:0] q_mask = (32'd1 << q_right) - 32'd1;

    // ---- Unified 256 KiB X_mem (64K words across four 16K x 32-bit banks) ----
    // X0_lo/X0_hi hold words 0..32767 (even/odd); X1_lo/X1_hi hold words 32768..65535.
    // X1_lo is reused as B_mem[0..16383] during VEC / LayerNorm (mutually exclusive with GEMM).
    reg [31:0] X0_lo [0:16383];
    reg [31:0] X0_hi [0:16383];
    reg [31:0] X1_lo [0:16383];
    reg [31:0] X1_hi [0:16383];
    reg [31:0] x0l1, x0h1, x1l1, x1h1, xl2, xh2;
    reg [31:0] x0la1, x0ha1, x1la1, x1ha1, xla2, xha2;
    reg        xs1, xb1, xba1;
    reg [31:0] xr2, br2;
    wire [63:0] x_use  = oa2 ? 64'h0101010101010101 : {xh2, xl2};     // a 列
    wire [63:0] x_useb = ob2 ? 64'h0101010101010101 : (vb2 ? {xha2, xla2} : 64'd0);   // b 列
    // Pack two rows per k as 25-bit signed: xa * 2^16 + xb, replicated across eight 3-lane banks.
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_0 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_1 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_2 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_3 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_4 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_5 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_6 [0:7];
    (* keep = "true", equivalent_register_removal = "no" *) reg signed [24:0] xpk_7 [0:7];
    integer pk;
    always @(posedge clk)
        for (pk = 0; pk < 8; pk = pk + 1) begin
            xpk_0[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_1[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_2[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_3[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_4[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_5[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_6[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
            xpk_7[pk] <= ($signed(x_use[pk*8 +: 8]) * 25'sd65536) + $signed(x_useb[pk*8 +: 8]);
        end

    wire x_we = M_AXI_RVALID && M_AXI_RREADY && to_X && !to_B;
    wire b_we = M_AXI_RVALID && M_AXI_RREADY && to_X && to_B;
    wire w_we = M_AXI_RVALID && M_AXI_RREADY && !to_X;

    // gather: one byte column (g_i[2:0]) of word pair g_pair; else a whole word
    wire [8:0] w_row_n = ld_g ? {g_pair, 1'b0} : w_row;
    wire [7:0] w_be    = ld_g ? (8'd1 << g_i[2:0]) : {{4{w_row[0]}}, {4{!w_row[0]}}};

    // Local reset buffer to relieve async_default recovery slack.
    (* max_fanout = 64 *) reg npu_rst_n_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) npu_rst_n_r <= 1'b0;
        else        npu_rst_n_r <= 1'b1;
    end

    // Register AXI R writes by 1 cycle across 6 lane-bank groups (4 lanes/copy) to ease long routing.
    always @(posedge clk or negedge npu_rst_n_r) begin
        if (!npu_rst_n_r) begin
            ww_en_0 <= 1'b0; ww_en_1 <= 1'b0; ww_en_2 <= 1'b0;
            ww_en_3 <= 1'b0; ww_en_4 <= 1'b0; ww_en_5 <= 1'b0;
            xw_en   <= 1'b0;
        end else begin
            ww_en_0 <= w_we; ww_en_1 <= w_we; ww_en_2 <= w_we;
            ww_en_3 <= w_we; ww_en_4 <= w_we; ww_en_5 <= w_we;
            xw_en   <= xc_on ? pk_we : x_we;
        end
    end
    always @(posedge clk) begin
        ww_wb_0   <= ld_wb;       ww_wb_1   <= ld_wb;       ww_wb_2   <= ld_wb;
        ww_wb_3   <= ld_wb;       ww_wb_4   <= ld_wb;       ww_wb_5   <= ld_wb;
        ww_lane_0 <= w_lane;      ww_lane_1 <= w_lane;      ww_lane_2 <= w_lane;
        ww_lane_3 <= w_lane;      ww_lane_4 <= w_lane;      ww_lane_5 <= w_lane;
        ww_row_0  <= w_row_n;       ww_row_1  <= w_row_n;       ww_row_2  <= w_row_n;
        ww_row_3  <= w_row_n;       ww_row_4  <= w_row_n;       ww_row_5  <= w_row_n;
        ww_data_0 <= M_AXI_RDATA; ww_data_1 <= M_AXI_RDATA; ww_data_2 <= M_AXI_RDATA;
        ww_data_3 <= M_AXI_RDATA; ww_data_4 <= M_AXI_RDATA; ww_data_5 <= M_AXI_RDATA;
        xw_idx    <= x_widx;
        xw_data   <= xc_on ? pk_d : M_AXI_RDATA;
        ww_gm_0   <= ld_g;        ww_gm_1   <= ld_g;        ww_gm_2   <= ld_g;
        ww_gm_3   <= ld_g;        ww_gm_4   <= ld_g;        ww_gm_5   <= ld_g;
        ww_be_0   <= w_be;        ww_be_1   <= w_be;        ww_be_2   <= w_be;
        ww_be_3   <= w_be;        ww_be_4   <= w_be;        ww_be_5   <= w_be;
    end

    // ===================== ④ VEC：逐元素運算 =====================
    reg [2:0]  v_kind;                  // 0 add, 1 sub, 2 mul, 3 squared diff, 4 LayerNorm tail
    (* equivalent_register_removal = "no" *) reg [3:0] v_is_mul_r;
    reg [16:0] v_Ha, v_Pa, v_Hb, v_Pb;  // 第 e 個元素：a 用 (e/Ha)%Pa、b 用 (e/Hb)%Pb
    reg [16:0] v_ha, v_hb, v_pb;        // 位址產生器：hold 計數、目前索引
    reg [16:0] v_ha_rem, v_hb_rem, v_pb_rem; // countdowns ({v_Ha}-v_ha, {v_Hb}-v_hb, {v_Pb}-v_pb)
    reg [17:0] v_pa;                    // 18 位元：X_mem 的位址要用完整的 [17:2]（不能有固定 0 的位元，
                                        //   否則串接的 BRAM 的 ADDR15 會接到常數，Vivado DRC REQP-1962）
    reg [17:0] v_pa_rem;                // remaining elements until v_pa wraps ({1'b0, v_Pa} - v_pa)
    reg [16:0] v_rem;                   // remaining elements until v_n (v_n - v_ecnt)
    reg        v_rem_ge4_r, v_rem_ge2_r, v_rem_eq4_r, v_rem_eq2_r, v_rem_eq1_r;
    reg        v_active;                // 引擎在跑（START 之後、STOP 之前）
    reg [1:0]  v_cnt;                   // 下一個送出的元素在 word 裡的第幾個 byte
    reg [31:0] vfifo [0:63];            // finished results (4 int8 per entry)
    reg [5:0]  vf_wr, vf_rd;
    reg [6:0]  vf_cnt;
    reg        v_nof;                   // no-FIFO: results skip the FIFO, stop after v_n elements
    reg        v_keep;                  // result words are written to B_mem in order
    reg [16:0] v_n, v_ecnt;             // no-FIFO element count, elements issued
    reg [13:0] v_kw;                    // keep: next B_mem word to write
    reg [7:0]  v_lr;                    // LayerNorm: row of the issued element (+1 each time a wraps)
    (* max_fanout = 8 *) reg v_ln_r;
    wire       v_ln   = v_ln_r;
    // May a new element issue: 64-entry FIFO keeps >= 16 slots headroom for WB bursts & in-flight words.
    wire       a_ldg  = ld_busy && to_X && !to_B;
    wire       a_ok   = !a_ldg || (x_widx_ge2 && (run_xa <= x_widx_m2));
    wire       v_go   = v_active && (v_nof || (vf_cnt < (v_ln ? 7'd40 : 7'd48))) && a_ok;
    // QSTART: 12 cycles in flight -> issue only below 48 entries (47 + 12 <= 59 < 64)
    wire       q_go   = q_active && (vf_cnt < 7'd48);

    // 列總和：每 R 個結果（int8）加成一列，存進 rsum_mem（給 MEAN 用，省掉再讀一次輸出）
    reg [16:0] v_rlen;                  // R（0 = 不算）
    reg        v_rlen_ok4_r, v_rlen_ok2_r, va_p1_r, va_h1_r, vb_p1_r, vb_h1_r;
    reg [16:0] v_rleft;                 // 這一列還剩幾個沒加
    reg [8:0]  v_row;                   // 第幾列（≥ 256 就不再寫）
    reg signed [31:0] v_racc;
    reg        vv12, vd12, vq12;        // stage 12: accumulate 1, 2, or 4 results into row sum
    reg signed [7:0] vo12, vo12_1, vo12_2, vo12_3;
    reg [31:0] rsum_mem [0:255];
    reg        v_rend_r;
    reg [7:0]  v_row_r;
    reg signed [31:0] v_rnext_r;
    wire signed [31:0] v_rnext = v_racc + {{24{vo12[7]}}, vo12} +
                                 ((vd12 || vq12) ? {{24{vo12_1[7]}}, vo12_1} : 32'sd0) +
                                 (vq12 ? ({{24{vo12_2[7]}}, vo12_2} + {{24{vo12_3[7]}}, vo12_3}) : 32'sd0);
    wire [16:0] v_rstep = vq12 ? 17'd4 : (vd12 ? 17'd2 : 17'd1);
    wire       v_rend  = vv12 && (v_rleft == v_rstep);
    always @(posedge clk) begin
        v_rend_r  <= v_rend && !v_row[8];
        v_row_r   <= v_row[7:0];
        v_rnext_r <= v_rnext;
        if (v_rend_r) rsum_mem[v_row_r] <= v_rnext_r;
    end

    reg signed [31:0] vt1 [0:255], vt1_b [0:255], vt1_c [0:255], vt1_d [0:255]; // a lookup tables (four read copies)
    reg signed [31:0] vt2 [0:255], vt2_b [0:255], vt2_c [0:255], vt2_d [0:255]; // b lookup tables (four read copies)

    // Pipeline tags: 1 issue -> 2 data -> 3 LUT -> 4 combine -> 5 s -> 6 lshift -> 7..10 mul -> 11 RDBP -> 12 clamp
    reg        vv1, vv2, vv3, vv4, vv5, vv6, vv7, vv8, vv9, vv10, vv11;
    reg        vd1_p, vd2_p, vd3_p, vd4_p, vd5_p, vd6_p, vd7_p, vd8_p, vd9_p, vd10_p, vd11_p;
    reg        vq1_p, vq2_p, vq3_p, vq4_p, vq5_p, vq6_p, vq7_p, vq8_p, vq9_p, vq10_p, vq11_p;
    reg [23:0] lnv;                     // LayerNorm pipeline valid bits (+2 for 4-stage npu_mul32_qph)
    reg [23:0] lnd;                     // LayerNorm dual-issue flag
    reg [47:0] lnj;                     // same, byte index of the element in its word (2 bits per stage)
    reg [1:0]  vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9, vj10, vj11;
    reg [1:0]  vsa1, vsa2, vsb1, vsb2;        // byte lane of element 0
    reg [1:0]  vsa1_1, vsa2_1, vsb1_1, vsb2_1; // byte lane of element 1 (dual/quad issue)
    reg [1:0]  vsa1_2, vsa2_2, vsb1_2, vsb2_2; // byte lane of element 2 (quad issue)
    reg [1:0]  vsa1_3, vsa2_3, vsb1_3, vsb2_3; // byte lane of element 3 (quad issue)
    reg signed [31:0] vta, vtb, vta_d, vtb_d, vd, vs, va2, vr;
    reg signed [31:0] vta1, vtb1, vta1_d, vtb1_d, vd1, vs1, va2_1, vr_1;
    reg signed [31:0] vta2, vtb2, vta2_d, vtb2_d, vd2, vs2, va2_2, vr_2;
    reg signed [31:0] vta3, vtb3, vta3_d, vtb3_d, vd3, vs3, va2_3, vr_3;
    reg [31:0] vres;

    // X_mem read address is always the registered run_xa (shared by RUN and VEC) to avoid DRC REQP-1962.
    wire        v_pa_hi_z    = (v_pa_rem[17:3] == 15'd0);
    wire        v_pa_eq1     = v_pa_hi_z && (v_pa_rem[2:0] == 3'd1);
    wire        v_pa_eq2     = v_pa_hi_z && (v_pa_rem[2:0] == 3'd2);
    wire        v_pa_eq4     = v_pa_hi_z && (v_pa_rem[2:0] == 3'd4);
    wire        va_wrap      = (v_ha_rem == 17'd1);
    wire [17:0] va_next      = !va_wrap ? v_pa : (v_pa_eq1 ? 18'd0 : v_pa + 1'b1);
    wire [17:0] va_rem_next  = !va_wrap ? v_pa_rem : (v_pa_eq1 ? {1'b0, v_Pa} : v_pa_rem - 18'd1);
    wire        vb_wrap      = (v_hb_rem == 17'd1);
    wire [16:0] vb_next      = !vb_wrap ? v_pb : ((v_pb_rem == 17'd1) ? 17'd0 : v_pb + 1'b1);
    wire [16:0] vb_rem_next  = !vb_wrap ? v_pb_rem : ((v_pb_rem == 17'd1) ? v_Pb : v_pb_rem - 17'd1);

    // Dual-issue address check: issue two elements when both lie in the same 32-bit word of X_mem and B_mem.
    wire        va_p1        = va_p1_r;
    wire        va_h1        = va_h1_r;
    wire        va_can2      = va_p1 || !va_wrap || (va_h1 && (|v_pa_rem[17:1]) && (v_pa[1:0] != 2'd3));
    wire        va_adv1      = !va_p1 && va_h1;
    wire [1:0]  vsa_b1       = va_adv1 ? (v_pa[1:0] + 2'd1) : v_pa[1:0];
    wire        va_wrap2     = !va_p1 && (v_ha_rem == 17'd2);
    wire [16:0] v_ha_2       = (va_p1 || va_h1 || va_wrap2) ? 17'd0 : (v_ha + 17'd2);
    wire [16:0] v_ha_rem_2   = (va_p1 || va_h1 || va_wrap2) ? v_Ha  : (v_ha_rem - 17'd2);
    wire [17:0] v_pa_2       = va_p1 ? 18'd0 :
                               va_h1 ? (v_pa_eq2 ? 18'd0 : (v_pa + 18'd2)) :
                               va_wrap2 ? (v_pa_eq1 ? 18'd0 : (v_pa + 18'd1)) : v_pa;
    wire [17:0] v_pa_rem_2   = va_p1 ? 18'd1 :
                               va_h1 ? (v_pa_eq2 ? {1'b0, v_Pa} : (v_pa_rem - 18'd2)) :
                               va_wrap2 ? (v_pa_eq1 ? {1'b0, v_Pa} : (v_pa_rem - 18'd1)) : v_pa_rem;

    wire        vb_p1        = vb_p1_r;
    wire        vb_h1        = vb_h1_r;
    wire        vb_can2      = vb_p1 || !vb_wrap || (vb_h1 && (|v_pb_rem[16:1]) && (v_pb[1:0] != 2'd3));
    wire        vb_adv1      = !vb_p1 && vb_h1;
    wire [1:0]  vsb_b1       = vb_adv1 ? (v_pb[1:0] + 2'd1) : v_pb[1:0];
    wire        vb_wrap2     = !vb_p1 && (v_hb_rem == 17'd2);
    wire [16:0] v_hb_2       = (vb_p1 || vb_h1 || vb_wrap2) ? 17'd0 : (v_hb + 17'd2);
    wire [16:0] v_hb_rem_2   = (vb_p1 || vb_h1 || vb_wrap2) ? v_Hb  : (v_hb_rem - 17'd2);
    wire [16:0] v_pb_2       = vb_p1 ? 17'd0 :
                               vb_h1 ? ((v_pb_rem == 17'd2) ? 17'd0 : (v_pb + 17'd2)) :
                               vb_wrap2 ? ((v_pb_rem == 17'd1) ? 17'd0 : (v_pb + 17'd1)) : v_pb;
    wire [16:0] v_pb_rem_2   = vb_p1 ? 17'd1 :
                               vb_h1 ? ((v_pb_rem == 17'd2) ? v_Pb : (v_pb_rem - 17'd2)) :
                               vb_wrap2 ? ((v_pb_rem == 17'd1) ? v_Pb : (v_pb_rem - 17'd1)) : v_pb_rem;

    wire       va_can4       = va_p1 || (|v_ha_rem[16:2]) ||
                               (va_h1 && (v_pa[1:0] == 2'd0) && (|v_pa_rem[17:2]));
    wire [1:0] vsa_b2        = va_adv1 ? 2'd2 : v_pa[1:0];
    wire [1:0] vsa_b3        = va_adv1 ? 2'd3 : v_pa[1:0];
    wire       va_wrap4      = !va_p1 && (v_ha_rem == 17'd4);
    wire [16:0] v_ha_4       = (va_p1 || va_h1 || va_wrap4) ? 17'd0 : (v_ha + 17'd4);
    wire [16:0] v_ha_rem_4   = (va_p1 || va_h1 || va_wrap4) ? v_Ha  : (v_ha_rem - 17'd4);
    wire [17:0] v_pa_4       = va_p1 ? 18'd0 :
                               va_h1 ? (v_pa_eq4 ? 18'd0 : (v_pa + 18'd4)) :
                               va_wrap4 ? (v_pa_eq1 ? 18'd0 : (v_pa + 18'd1)) : v_pa;
    wire [17:0] v_pa_rem_4   = va_p1 ? 18'd1 :
                               va_h1 ? (v_pa_eq4 ? {1'b0, v_Pa} : (v_pa_rem - 18'd4)) :
                               va_wrap4 ? (v_pa_eq1 ? {1'b0, v_Pa} : (v_pa_rem - 18'd1)) : v_pa_rem;

    wire       vb_can4       = vb_p1 || (|v_hb_rem[16:2]) ||
                               (vb_h1 && (v_pb[1:0] == 2'd0) && (|v_pb_rem[16:2]));
    wire [1:0] vsb_b2        = vb_adv1 ? 2'd2 : v_pb[1:0];
    wire [1:0] vsb_b3        = vb_adv1 ? 2'd3 : v_pb[1:0];
    wire       vb_wrap4      = !vb_p1 && (v_hb_rem == 17'd4);
    wire [16:0] v_hb_4       = (vb_p1 || vb_h1 || vb_wrap4) ? 17'd0 : (v_hb + 17'd4);
    wire [16:0] v_hb_rem_4   = (vb_p1 || vb_h1 || vb_wrap4) ? v_Hb  : (v_hb_rem - 17'd4);
    wire [16:0] v_pb_4       = vb_p1 ? 17'd0 :
                               vb_h1 ? ((v_pb_rem == 17'd4) ? 17'd0 : (v_pb + 17'd4)) :
                               vb_wrap4 ? ((v_pb_rem == 17'd1) ? 17'd0 : (v_pb + 17'd1)) : v_pb;
    wire [16:0] v_pb_rem_4   = vb_p1 ? 17'd1 :
                               vb_h1 ? ((v_pb_rem == 17'd4) ? v_Pb : (v_pb_rem - 17'd4)) :
                               vb_wrap4 ? ((v_pb_rem == 17'd1) ? v_Pb : (v_pb_rem - 17'd1)) : v_pb_rem;

    wire       v_quad    = !v_ln && (v_cnt == 2'd0) &&
                           (!(v_nof || wb_active) || v_rem_ge4_r) &&
                           v_rlen_ok4_r &&
                           va_can4 && vb_can4;
    wire       v_ln_can2 = va_h1 && !va_p1 && (|v_pa_rem[17:1]) && (v_pa[1:0] != 2'd3);
    wire       v_dual_raw = !v_cnt[0] &&
                            (!(v_nof || wb_active) || v_rem_ge2_r) &&
                            v_rlen_ok2_r &&
                            (v_ln ? v_ln_can2 : va_can2) && vb_can2;
    wire       v_dual    = !v_quad && v_dual_raw;

    wire [15:0] v_pa_wp1 = v_pa[17:2] + 16'd1;
    wire        va_1_zero = va_p1 || (va_wrap && v_pa_eq1);
    wire        va_1_inc  = !va_p1 && va_wrap && !v_pa_eq1 && (v_pa[1:0] == 2'd3);
    wire        va_2_zero = va_p1 || (va_h1 ? v_pa_eq2 : (va_wrap2 && v_pa_eq1));
    wire        va_2_inc  = !va_p1 && (va_h1 ? (!v_pa_eq2 && v_pa[1])
                                              : (va_wrap2 && !v_pa_eq1 && (v_pa[1:0] == 2'd3)));
    wire        va_4_zero = va_p1 || (va_h1 ? v_pa_eq4 : (va_wrap4 && v_pa_eq1));
    wire        va_4_inc  = !va_p1 && (va_h1 ? !v_pa_eq4
                                              : (va_wrap4 && !v_pa_eq1 && (v_pa[1:0] == 2'd3)));
    (* dont_touch = "yes" *) wire [15:0] v_xa_1 = va_1_zero ? 16'd0 : (va_1_inc ? v_pa_wp1 : v_pa[17:2]);
    (* dont_touch = "yes" *) wire [15:0] v_xa_2 = va_2_zero ? 16'd0 : (va_2_inc ? v_pa_wp1 : v_pa[17:2]);
    (* dont_touch = "yes" *) wire [15:0] v_xa_4 = va_4_zero ? 16'd0 : (va_4_inc ? v_pa_wp1 : v_pa[17:2]);
    wire [15:0] v_next_xa = v_quad ? v_xa_4 : (v_dual_raw ? v_xa_2 : v_xa_1);

    // B_mem write controls (declared before Port A X1_lo muxing)
    reg        bw_en;
    reg [13:0] bw_addr;
    reg [31:0] bw_data;

    // Port A: loader / keep writes or RUN row-b read when idle.
    wire [13:0] x0a_addr = xw_en ? xw_idx[14:1] : x_widx[14:1];
    wire [13:0] x1a_addr = bw_en ? bw_addr : (xw_en ? xw_idx[14:1] : x_widx[14:1]);
    wire        x0_lo_we = xw_en && !xw_idx[15] && !xw_idx[0];
    wire        x0_hi_we = xw_en && !xw_idx[15] &&  xw_idx[0];
    wire        x1_lo_we = bw_en || (xw_en && xw_idx[15] && !xw_idx[0]);
    wire        x1_hi_we = xw_en &&  xw_idx[15] &&  xw_idx[0];
    wire [31:0] x1_lo_wd = bw_en ? bw_data : xw_data;
    always @(posedge clk) begin
        if (x0_lo_we) X0_lo[x0a_addr] <= xw_data;
        x0la1 <= X0_lo[x0a_addr];
    end
    always @(posedge clk) begin
        if (x0_hi_we) X0_hi[x0a_addr] <= xw_data;
        x0ha1 <= X0_hi[x0a_addr];
    end
    always @(posedge clk) begin
        if (x1_lo_we) X1_lo[x1a_addr] <= x1_lo_wd;
        x1la1 <= X1_lo[x1a_addr];
    end
    always @(posedge clk) begin
        if (x1_hi_we) X1_hi[x1a_addr] <= xw_data;
        x1ha1 <= X1_hi[x1a_addr];
    end
    // Port B: RUN row-a read, VEC / SMX stream A (X0), and VEC stream B (X1_lo).
    wire [13:0] x1b_addr = (rs_state == RS_RUN) ? run_xa[14:1] : v_pb[15:2];
    always @(posedge clk) begin
        xba1 <= x_widx[15];
        xla2 <= xba1 ? x1la1 : x0la1;
        xha2 <= xba1 ? x1ha1 : x0ha1;
        x0l1 <= X0_lo[run_xa[14:1]];
        x0h1 <= X0_hi[run_xa[14:1]];
        x1l1 <= X1_lo[x1b_addr];
        x1h1 <= X1_hi[run_xa[14:1]];
        xs1  <= run_xa[0];
        xb1  <= run_xa[15];
        xl2  <= xb1 ? x1l1 : x0l1;
        xh2  <= xb1 ? x1h1 : x0h1;
        xr2  <= xs1 ? x0h1 : x0l1;
        br2  <= x1l1;
    end

    // Final stage: add output offset, clamp in parallel using pre-registered bounds, and pack 1, 2, or 4 bytes per cycle.
    reg signed [32:0] q_min_m_off, q_max_m_off;
    // Each requantizer has its own copy of the fine shift amount (short nets).
    (* keep = "true", equivalent_register_removal = "no" *) reg [1:0] vq_f [0:3], qr_f [0:3];
    integer vqk;
    always @(posedge clk)
        for (vqk = 0; vqk < 4; vqk = vqk + 1) begin
            vq_f[vqk] <= q_right[1:0];
            qr_f[vqk] <= q_right[1:0];
        end
    always @(posedge clk) begin
        q_min_m_off   <= $signed({q_min[31], q_min}) - $signed({q_off[31], q_off});
        q_max_m_off   <= $signed({q_max[31], q_max}) - $signed({q_off[31], q_off});
    end
    wire signed [31:0] v_o_raw  = vr + q_off;
    wire signed [31:0] v_o      = ($signed({vr[31], vr}) < q_min_m_off) ? q_min : (($signed({vr[31], vr}) > q_max_m_off) ? q_max : v_o_raw);
    wire signed [31:0] v_o1_raw = vr_1 + q_off;
    wire signed [31:0] v_o1     = ($signed({vr_1[31], vr_1}) < q_min_m_off) ? q_min : (($signed({vr_1[31], vr_1}) > q_max_m_off) ? q_max : v_o1_raw);
    wire signed [31:0] v_o2_raw = vr_2 + q_off;
    wire signed [31:0] v_o2     = ($signed({vr_2[31], vr_2}) < q_min_m_off) ? q_min : (($signed({vr_2[31], vr_2}) > q_max_m_off) ? q_max : v_o2_raw);
    wire signed [31:0] v_o3_raw = vr_3 + q_off;
    wire signed [31:0] v_o3     = ($signed({vr_3[31], vr_3}) < q_min_m_off) ? q_min : (($signed({vr_3[31], vr_3}) > q_max_m_off) ? q_max : v_o3_raw);
    wire       q_push = qv11;
    wire       s_push;            // SMX pass B
    wire [31:0] s_word;
    wire       v_wdone = vv11 && (vq11_p ? 1'b1 : (vd11_p ? (vj11 == 2'd2) : (vj11 == 2'd3)));
    wire [31:0] v_word_out = vq11_p ? {v_o3[7:0], v_o2[7:0], v_o1[7:0], v_o[7:0]} :
                             vd11_p ? {v_o1[7:0], v_o[7:0], vres[15:0]} : {v_o[7:0], vres[23:0]};
    wire       v_push = (v_wdone && !v_nof) || q_push || s_push;
    // Single-cycle combinational handshake using dedicated 1-bit shadow regs for NPU_done timing.
    (* max_fanout = 4 *) reg npu_state_idle_r, npu_state_vpop_r, vf_ne_r;
    wire       fast_vread      = npu_state_idle_r && NPU_start && (funct3_i[2:0] == F3_VEC) && funct7_i[0] && vf_ne_r;
    (* dont_touch = "yes" *) wire fast_vread_done = npu_state_idle_r && NPU_start && (funct3_i[2:0] == F3_VEC) && funct7_i[0] && vf_ne_r;
    wire       fast_vpop       = npu_state_vpop_r && vf_ne_r;
    wire       fast_set        = npu_state_idle_r && NPU_start && (funct3_i[2:0] == F3_SET) && funct7_i[0];
    assign     NPU_done        = npu_done_r || fast_vread_done || fast_vpop || fast_set;
    assign     NPU_out         = (fast_vread || fast_vpop) ? vfifo[vf_rd] : npu_out_r;

    // VEC READ pop (decoupled from cmd_ok since READ always has cmd_ok == 1)
    wire       v_rd_now = (state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_VEC) && (funct7_i[0] || (rs1_i[1:0] == 2'd1));
    wire       wb_pop   = (wb_state == WB_AW && M_AXI_AWVALID && M_AXI_AWREADY) ||
                          (wb_state == WB_W  && M_AXI_WVALID  && M_AXI_WREADY && !M_AXI_WLAST);
    wire       v_pop    = (((state == S_VPOP) || v_rd_now) && (vf_cnt != 7'd0)) || wb_pop;
    // QSTART 最後一級：+ out_off、clamp、打包 4 個（再打一拍進 vfifo，切斷 19 級組合路徑）
    reg [31:0] q_word, q_word_r;
    integer qk;
    always @(*) begin
        q_word = 32'd0;
        for (qk = 0; qk < 4; qk = qk + 1) begin : qclamp
            reg [7:0] o_lo;
            o_lo = qr[qk][7:0] + q_off[7:0];
            q_word[qk*8 +: 8] = ($signed({qr[qk][31], qr[qk]}) < q_min_m_off) ? q_min[7:0] :
                                ($signed({qr[qk][31], qr[qk]}) > q_max_m_off) ? q_max[7:0] : o_lo;
        end
    end
    always @(posedge clk) q_word_r <= q_word;
    always @(posedge clk) begin
        if (set_cmd && rs1_i[15:12] == 4'd11) begin
            qlut0[rs1_i[7:0]] <= rs2_i[7:0];
            qlut1[rs1_i[7:0]] <= rs2_i[7:0];
            qlut2[rs1_i[7:0]] <= rs2_i[7:0];
            qlut3[rs1_i[7:0]] <= rs2_i[7:0];
        end
        q_word_lut <= q_lut_en ? {qlut3[q_word_r[31:24] + 8'd128],
                                  qlut2[q_word_r[23:16] + 8'd128],
                                  qlut1[q_word_r[15:8]  + 8'd128],
                                  qlut0[q_word_r[7:0]   + 8'd128]}
                               : q_word_r;
    end
    always @(posedge clk) if (v_push) vfifo[vf_wr] <= q_push ? q_word_lut : s_push ? s_word : v_word_out;
    // Register B_mem write enable/addr/data for X1_lo Port A.
    always @(posedge clk) begin
        bw_en   <= b_we || (v_wdone && v_keep);
        bw_addr <= b_we ? x_widx[13:0] : v_kw;
        bw_data <= to_B ? M_AXI_RDATA : v_word_out;
    end

    wire signed [7:0] v_a  = xr2[{vsa2, 3'b000} +: 8];
    wire signed [7:0] v_b  = br2[{vsb2, 3'b000} +: 8];
    wire signed [7:0] v_a1 = xr2[{vsa2_1, 3'b000} +: 8];
    wire signed [7:0] v_b1 = br2[{vsb2_1, 3'b000} +: 8];
    wire signed [7:0] v_a2 = xr2[{vsa2_2, 3'b000} +: 8];
    wire signed [7:0] v_b2 = br2[{vsb2_2, 3'b000} +: 8];
    wire signed [7:0] v_a3 = xr2[{vsa2_3, 3'b000} +: 8];
    wire signed [7:0] v_b3 = br2[{vsb2_3, 3'b000} +: 8];

    // Table writes (SET 3 and 4)
    wire vt_we = set_cmd;
    always @(posedge clk) begin
        if (vt_we && rs1_i[15:12] == 4'd3) begin
            vt1[rs1_i[7:0]]   <= rs2_i;
            vt1_b[rs1_i[7:0]] <= rs2_i;
            vt1_c[rs1_i[7:0]] <= rs2_i;
            vt1_d[rs1_i[7:0]] <= rs2_i;
        end
        if (vt_we && rs1_i[15:12] == 4'd4) begin
            vt2[rs1_i[7:0]]   <= rs2_i;
            vt2_b[rs1_i[7:0]] <= rs2_i;
            vt2_c[rs1_i[7:0]] <= rs2_i;
            vt2_d[rs1_i[7:0]] <= rs2_i;
        end
    end

    // All 4 VEC lanes stage-5 products fit in 18x18 (1 DSP48E1 each) for all valid int8 MUL/SQDIFF.
    wire signed [17:0] vm0_a = v_is_mul_r[0] ? vta_d[17:0]  : vd[17:0];
    wire signed [17:0] vm0_b = v_is_mul_r[0] ? vtb_d[17:0]  : vd[17:0];
    wire signed [17:0] vm1_a = v_is_mul_r[1] ? vta1_d[17:0] : vd1[17:0];
    wire signed [17:0] vm1_b = v_is_mul_r[1] ? vtb1_d[17:0] : vd1[17:0];
    wire signed [17:0] vm2_a = v_is_mul_r[2] ? vta2_d[17:0] : vd2[17:0];
    wire signed [17:0] vm2_b = v_is_mul_r[2] ? vtb2_d[17:0] : vd2[17:0];
    wire signed [17:0] vm3_a = v_is_mul_r[3] ? vta3_d[17:0] : vd3[17:0];
    wire signed [17:0] vm3_b = v_is_mul_r[3] ? vtb3_d[17:0] : vd3[17:0];
    wire signed [35:0] vp0_raw = vm0_a * vm0_b;
    wire signed [35:0] vp1_raw = vm1_a * vm1_b;
    wire signed [35:0] vp2_raw = vm2_a * vm2_b;
    wire signed [35:0] vp3_raw = vm3_a * vm3_b;

    // VEC data pipeline (lane 0 + dual-issue lane 1 + quad-issue lanes 2, 3)
    always @(posedge clk) begin
        // 3: table lookup (LayerNorm: xm, bb of stage 23 on lanes 0, 1)
        vta  <= vt1[(v_ln ? ln_xm23 : v_a) + 8'd128];
        vtb  <= vt2[(v_ln ? ln_b21  : v_b) + 8'd128];
        vta1 <= vt1_b[(v_ln ? ln_xm23_1 : v_a1) + 8'd128];
        vtb1 <= vt2_b[(v_ln ? ln_b21_1  : v_b1) + 8'd128];
        vta2 <= vt1_c[v_a2 + 8'd128];
        vtb2 <= vt2_c[v_b2 + 8'd128];
        vta3 <= vt1_d[v_a3 + 8'd128];
        vtb3 <= vt2_d[v_b3 + 8'd128];
        // 4: combine (delay inputs 1 cycle so MUL and SQDIFF share one multiplier per lane in stage 5)
        vd     <= (v_kind == 3'd0 || v_kind == 3'd4) ? vta + vtb : vta - vtb;
        vd1    <= (v_kind == 3'd0 || v_kind == 3'd4) ? vta1 + vtb1 : vta1 - vtb1;
        vd2    <= (v_kind == 3'd0) ? vta2 + vtb2 : vta2 - vtb2;
        vd3    <= (v_kind == 3'd0) ? vta3 + vtb3 : vta3 - vtb3;
        vta_d  <= vta;   vtb_d  <= vtb;
        vta1_d <= vta1;  vtb1_d <= vtb1;
        vta2_d <= vta2;  vtb2_d <= vtb2;
        vta3_d <= vta3;  vtb3_d <= vtb3;
        // 5: s
        vs  <= (v_kind == 3'd2 || v_kind == 3'd3) ? vp0_raw[31:0] : vd;
        vs1 <= (v_kind == 3'd2 || v_kind == 3'd3) ? vp1_raw[31:0] : vd1;
        vs2 <= (v_kind == 3'd2 || v_kind == 3'd3) ? vp2_raw[31:0] : vd2;
        vs3 <= (v_kind == 3'd2 || v_kind == 3'd3) ? vp3_raw[31:0] : vd3;
        // 6..9: MBQM (32x32 multipliers shared with QSTART qp[0..3]/qp2[0..3])
        va2   <= vs <<< q_left;
        va2_1 <= vs1 <<< q_left;
        va2_2 <= vs2 <<< q_left;
        va2_3 <= vs3 <<< q_left;
        vr    <= rdbp_fine(qpc[0], qpg[0], qps[0], vq_f[0]);
        vr_1  <= rdbp_fine(qpc[1], qpg[1], qps[1], vq_f[1]);
        vr_2  <= rdbp_fine(qpc[2], qpg[2], qps[2], vq_f[2]);
        vr_3  <= rdbp_fine(qpc[3], qpg[3], qps[3], vq_f[3]);
    end


    // ===================== ⑥ LayerNorm tail (VEC kind 4) =====================
    // The last 5 ops of the TFLM LayerNorm, per element; each value is requantized to int8 as its op does (bit exact):
    //   g   = MUL(rs[r], gamma[c])        rs: one per row (lnR); gamma: stream a (X_mem, Ha = 1, Pa = columns)
    //   xm  = MUL(x, g)                   x: stream b (B_mem)
    //   mm  = MUL(mean[r], g)             mean: one per row (lnR)
    //   bb  = SUB(beta[c], mm) = clamp(MBQM(lnC[c] - lnT[mm]) + off)   lnC[c]: beta[c] scaled by the CPU
    //   out = ADD(xm, bb)                 uses vt1 / vt2 and the normal VEC output requant (stage 3 on)
    // MUL: clamp(MBQM((u + ou) * (v + ov)) + off), right shift only (the CPU checks shift <= 0). r = row (v_lr), c = index into a.
    // Pipeline: 1 issue -> 2 data, lnR -> 3 g product -> 8 g -> 9 xm, mm products -> 14 xm, mm -> 15 lnT, lnC lookup -> 16 subtract -> 21 bb
    reg        [15:0] lnR [0:255];
    reg signed [31:0] lnC [0:511], lnC_b [0:511];
    reg signed [31:0] lnT [0:255], lnT_b [0:255];
    // Parameters (SET 6, rs1[4:0]): g 0-6, xm 8-14, mm 16-22 (mult, shift, off, min, max, ou, ov), bb 24-28 (mult, shift, off, min, max)
    reg signed [31:0] lg_m, lx_m, lm_m, lb_m;
    reg        [4:0]  lg_r, lx_r, lm_r, lb_l, lb_r;
    reg signed [31:0] lg_off, lg_min, lg_max, lx_off, lx_min, lx_max, lm_off, lm_min, lm_max, lb_off, lb_min, lb_max;
    reg signed [8:0]  lg_oa, lg_ob, lx_oa, lx_ob, lm_oa, lm_ob;
    wire ln_set = set_cmd;
    always @(posedge clk) begin
        if (ln_set && rs1_i[15:12] == 4'd7) begin
            lnT[rs1_i[7:0]]   <= rs2_i;
            lnT_b[rs1_i[7:0]] <= rs2_i;
        end
        if (ln_set && rs1_i[15:12] == 4'd8) begin
            lnC[rs1_i[8:0]]   <= rs2_i;
            lnC_b[rs1_i[8:0]] <= rs2_i;
        end
        if (ln_set && rs1_i[15:12] == 4'd9) lnR[rs1_i[7:0]] <= rs2_i[15:0];
        if (ln_set && rs1_i[15:12] == 4'd6)
            case (rs1_i[4:0])
                5'd0:  lg_m <= rs2_i;
                5'd1:  lg_r <= 5'd0 - rs2_i[4:0];
                5'd2:  lg_off <= rs2_i;
                5'd3:  lg_min <= rs2_i;
                5'd4:  lg_max <= rs2_i;
                5'd5:  lg_oa <= rs2_i[8:0];
                5'd6:  lg_ob <= rs2_i[8:0];
                5'd8:  lx_m <= rs2_i;
                5'd9:  lx_r <= 5'd0 - rs2_i[4:0];
                5'd10: lx_off <= rs2_i;
                5'd11: lx_min <= rs2_i;
                5'd12: lx_max <= rs2_i;
                5'd13: lx_oa <= rs2_i[8:0];
                5'd14: lx_ob <= rs2_i[8:0];
                5'd16: lm_m <= rs2_i;
                5'd17: lm_r <= 5'd0 - rs2_i[4:0];
                5'd18: lm_off <= rs2_i;
                5'd19: lm_min <= rs2_i;
                5'd20: lm_max <= rs2_i;
                5'd21: lm_oa <= rs2_i[8:0];
                5'd22: lm_ob <= rs2_i[8:0];
                5'd24: lb_m <= rs2_i;
                5'd25: begin   // shift: positive = left, negative = right
                    lb_l <= rs2_i[31] ? 5'd0 : rs2_i[4:0];
                    lb_r <= rs2_i[31] ? (5'd0 - rs2_i[4:0]) : 5'd0;
                end
                5'd26: lb_off <= rs2_i;
                5'd27: lb_min <= rs2_i;
                5'd28: lb_max <= rs2_i;
                default: ;
            endcase
    end

    reg        [8:0]  ln_c1, ln_c2, ln_c2b, ln_c3, ln_c4, ln_c5, ln_c6, ln_c7, ln_c8, ln_c8b, ln_c9, ln_c10, ln_c11, ln_c12, ln_c13, ln_c14;
    reg        [7:0]  ln_r1;
    reg        [15:0] ln_q2;
    reg signed [9:0]  ln_rs2b, ln_ga2b, ln_ga2b_1;
    reg signed [17:0] ln_gp3, ln_gp3_1;
    reg signed [7:0]  ln_x2b, ln_x3, ln_x4, ln_x5, ln_x6, ln_x7, ln_x8;
    reg signed [7:0]  ln_x2b_1, ln_x3_1, ln_x4_1, ln_x5_1, ln_x6_1, ln_x7_1, ln_x8_1;
    reg signed [7:0]  ln_mn2b, ln_mn3, ln_mn4, ln_mn5, ln_mn6, ln_mn7, ln_mn8;
    reg signed [9:0]  ln_xa8b, ln_ga8b, ln_ma8b, ln_gma8b;
    reg signed [9:0]  ln_xa8b_1, ln_ga8b_1, ln_ma8b_1, ln_gma8b_1;
    reg signed [19:0] ln_xp9, ln_mp9, ln_xp9_1, ln_mp9_1;
    reg signed [7:0]  ln_xm15, ln_xm16, ln_xm17, ln_xm18, ln_xm19, ln_xm20, ln_xm21, ln_xm22, ln_xm23;
    reg signed [7:0]  ln_xm15_1, ln_xm16_1, ln_xm17_1, ln_xm18_1, ln_xm19_1, ln_xm20_1, ln_xm21_1, ln_xm22_1, ln_xm23_1;
    reg signed [31:0] ln_t15, ln_cb15, ln_d16, ln_ba17, ln_br20;
    reg signed [31:0] ln_t15_1, ln_cb15_1, ln_d16_1, ln_ba17_1, ln_br20_1;
    reg signed [7:0]  ln_b21, ln_b21_1;
    wire signed [7:0] ln_g8, ln_xm14, ln_mm14;
    wire signed [7:0] ln_g8_1, ln_xm14_1, ln_mm14_1;
    always @(posedge clk) begin
        if (v_go) begin ln_c1 <= v_pa[8:0]; ln_r1 <= v_lr; end
        // 2
        ln_q2 <= lnR[ln_r1];
        ln_c2 <= ln_c1;
        // 2b: pre-add before g multiply
        ln_rs2b   <= $signed(ln_q2[15:8]) + lg_oa;
        ln_ga2b   <= v_a + lg_ob;
        ln_ga2b_1 <= v_a1 + lg_ob;
        ln_x2b    <= v_b;
        ln_x2b_1  <= v_b1;
        ln_mn2b   <= ln_q2[7:0];
        ln_c2b    <= ln_c2;
        // 3: g product (rs + ou) * (gamma + ov)
        ln_gp3   <= ln_rs2b * ln_ga2b;
        ln_gp3_1 <= ln_rs2b * ln_ga2b_1;
        ln_x3    <= ln_x2b;
        ln_x3_1  <= ln_x2b_1;
        ln_mn3   <= ln_mn2b;
        ln_c3    <= ln_c2b;
        ln_x4 <= ln_x3;  ln_x5 <= ln_x4;  ln_x6 <= ln_x5;  ln_x7 <= ln_x6;  ln_x8 <= ln_x7;
        ln_x4_1 <= ln_x3_1;  ln_x5_1 <= ln_x4_1;  ln_x6_1 <= ln_x5_1;  ln_x7_1 <= ln_x6_1;  ln_x8_1 <= ln_x7_1;
        ln_mn4 <= ln_mn3;  ln_mn5 <= ln_mn4;  ln_mn6 <= ln_mn5;  ln_mn7 <= ln_mn6;  ln_mn8 <= ln_mn7;
        ln_c4 <= ln_c3;  ln_c5 <= ln_c4;  ln_c6 <= ln_c5;  ln_c7 <= ln_c6;  ln_c8 <= ln_c7;
        // 8b: pre-add before xm, mm multiplies
        ln_xa8b   <= ln_x8 + lx_oa;
        ln_ga8b   <= ln_g8 + lx_ob;
        ln_ma8b   <= ln_mn8 + lm_oa;
        ln_gma8b  <= ln_g8 + lm_ob;
        ln_xa8b_1 <= ln_x8_1 + lx_oa;
        ln_ga8b_1 <= ln_g8_1 + lx_ob;
        ln_ma8b_1 <= ln_mn8 + lm_oa;
        ln_gma8b_1 <= ln_g8_1 + lm_ob;
        ln_c8b    <= ln_c8;
        ln_c9 <= ln_c8b;
        ln_c10 <= ln_c9;  ln_c11 <= ln_c10;  ln_c12 <= ln_c11;  ln_c13 <= ln_c12;  ln_c14 <= ln_c13;
        // 9: xm, mm products
        ln_xp9   <= ln_xa8b * ln_ga8b;
        ln_mp9   <= ln_ma8b * ln_gma8b;
        ln_xp9_1 <= ln_xa8b_1 * ln_ga8b_1;
        ln_mp9_1 <= ln_ma8b_1 * ln_gma8b_1;
        // 15: lookup; 16: requant input of bb; 17..21: bb requant via shared qp[2..3]/qp2[2..3]
        ln_t15    <= lnT[ln_mm14 + 8'd128];
        ln_cb15   <= lnC[ln_c14];
        ln_t15_1  <= lnT_b[ln_mm14_1 + 8'd128];
        ln_cb15_1 <= lnC_b[ln_c14 + 9'd1];
        ln_xm15   <= ln_xm14;
        ln_xm15_1 <= ln_xm14_1;
        ln_d16    <= ln_cb15 - ln_t15;
        ln_d16_1  <= ln_cb15_1 - ln_t15_1;
        ln_ba17   <= ln_d16 <<< lb_l;
        ln_ba17_1 <= ln_d16_1 <<< lb_l;
        begin : lnb_rdbp
            reg signed [31:0] v, v1;
            ln_br20   <= rdbp_fine(qpc[2], qpg[2], qps[2], lb_r[1:0]);
            ln_br20_1 <= rdbp_fine(qpc[3], qpg[3], qps[3], lb_r[1:0]);
            v  = ln_br20 + lb_off;
            ln_b21   <= (v < lb_min) ? lb_min[7:0] : ((v > lb_max) ? lb_max[7:0] : v[7:0]);
            v1 = ln_br20_1 + lb_off;
            ln_b21_1 <= (v1 < lb_min) ? lb_min[7:0] : ((v1 > lb_max) ? lb_max[7:0] : v1[7:0]);
        end
        ln_xm16 <= ln_xm15;  ln_xm17 <= ln_xm16;  ln_xm18 <= ln_xm17;
        ln_xm19 <= ln_xm18;  ln_xm20 <= ln_xm19;  ln_xm21 <= ln_xm20;
        ln_xm22 <= ln_xm21;  ln_xm23 <= ln_xm22;
        ln_xm16_1 <= ln_xm15_1;  ln_xm17_1 <= ln_xm16_1;  ln_xm18_1 <= ln_xm17_1;
        ln_xm19_1 <= ln_xm18_1;  ln_xm20_1 <= ln_xm19_1;  ln_xm21_1 <= ln_xm20_1;
        ln_xm22_1 <= ln_xm21_1;  ln_xm23_1 <= ln_xm22_1;
    end
    npu_rq #(.W(18), .LSH(0)) u_lng (.clk(clk), .s(ln_gp3), .mult(lg_m), .left(5'd0), .right(lg_r),
        .off(lg_off), .mn(lg_min), .mx(lg_max), .o(ln_g8));
    npu_rq #(.W(20), .LSH(0)) u_lnx (.clk(clk), .s(ln_xp9), .mult(lx_m), .left(5'd0), .right(lx_r),
        .off(lx_off), .mn(lx_min), .mx(lx_max), .o(ln_xm14));
    npu_rq #(.W(20), .LSH(0)) u_lnm (.clk(clk), .s(ln_mp9), .mult(lm_m), .left(5'd0), .right(lm_r),
        .off(lm_off), .mn(lm_min), .mx(lm_max), .o(ln_mm14));
    npu_rq #(.W(18), .LSH(0)) u_lng_1 (.clk(clk), .s(ln_gp3_1), .mult(lg_m), .left(5'd0), .right(lg_r),
        .off(lg_off), .mn(lg_min), .mx(lg_max), .o(ln_g8_1));
    npu_rq #(.W(20), .LSH(0)) u_lnx_1 (.clk(clk), .s(ln_xp9_1), .mult(lx_m), .left(5'd0), .right(lx_r),
        .off(lx_off), .mn(lx_min), .mx(lx_max), .o(ln_xm14_1));
    npu_rq #(.W(20), .LSH(0)) u_lnm_1 (.clk(clk), .s(ln_mp9_1), .mult(lm_m), .left(5'd0), .right(lm_r),
        .off(lm_off), .mn(lm_min), .mx(lm_max), .o(ln_mm14_1));

    // ===================== ⑤ SMX：int8 softmax =====================
    // pass A（每列）：送 L 個元素找 max → 再送同樣 L 個元素，sum += accT[max - x] → 寫 max_mem、sum_mem
    // pass B（全部元素）：out = clamp(RDBP((scale[r] * expT[max[r] - x] + 2^30) >> 31, exp[r]) - 128)
    // 兩個 pass 都用 run_xa 讀 X_mem（一拍一個元素），和 VEC 一樣「run_xa 提前一拍放好要送出的元素」。
    reg        sa_active;          // pass A 在跑
    reg        sb_active;          // pass B 在跑
    reg [8:0]  sm_L;               // 每列幾個元素
    reg [10:0] sm_rows;            // 幾列
    reg [16:0] sm_ba;              // 這拍送出的元素的 byte 位址（X_mem 裡）
    reg [16:0] sm_rs;              // 這列第一個元素的 byte 位址
    reg [16:0] sm_rs_next;         // next row start byte address (sm_rs + sm_rstep)
    reg [8:0]  sm_c;               // 這列的第幾個元素
    reg [8:0]  sm_c_rem;           // remaining elements in row (sm_L - sm_c)
    reg        sa_rem_ge2_r, sa_rem_ge4_r, sa_rem_hi_z_r, sb_rem_hi_z_r;
    reg [10:0] sm_r;               // 送出的元素在第幾列
    reg        sm_ph;              // pass A：0 找 max、1 加總
    reg [10:0] sm_done;            // pass A 已經寫好 sum 的列數
    reg [10:0] sm_rd_r;            // READ_SUM 要的列

    // pass A pipeline: 1 issue -> 2 data (1..4 byte max / 1..2 byte d) -> 3 accT LUT -> 4 accumulate -> 5 write sum_mem
    reg        sav1, sav2, sav3, sav4, sav5;   // stages 3..5 only carry sum phase elements
    reg        sa_mx_wr, sa_mx_wr1;            // 2-stage registered max_mem write enable
    reg        sap1, sap2;                     // phase (0 = max, 1 = sum)
    reg        saf1, saf2, saf3, saf4, saf_m;  // first beat of this phase
    reg        sal1, sal2, sal3, sal4, sal5;   // last beat of this phase
    reg        sad1, sad2, sad3, sad4;         // sum phase dual-element flag
    reg [3:0]  sa_be1, sa_be2;                 // max phase active byte mask
    reg [1:0]  sas1, sas2;                     // first byte offset in word
    reg [9:0]  sar1, sar2, sar3, sar4, sar5, sar_m, sar_m2; // row index
    reg        sam_v, sa_max_wait;
    (* extract_enable = "no" *) reg signed [7:0] sm_mx, mx_01_r, mx_23_r;
    reg [7:0]  sa_d, sa_d1;
    reg [31:0] sa_e, sa_e1, sa_acc;

    // pass B 管線：1 送出（讀列參數）→ 2 資料到（d）→ 3 查 expT → 4 乘 → 5 乘法管線 → 6 RDBP → 7 -128、打包
    reg        sm_pad4, sm_in_pad4;
    reg        sm_padm;          // START_B rs1[1]: the padding bytes of pad4 are -128 instead of 0
    wire [7:0] sm_fill = {sm_padm, 7'd0};
    reg [1:0]  sm_ob;
    wire [9:0] sm_rstep = sm_in_pad4 ? (({1'b0, sm_L} + 10'd3) & ~10'd3) : {1'b0, sm_L};
    reg [1:0]  sb_rj1, sb_rj2;
    reg        sbv1, sbv2, sbv3, sbv4, sbv5, sbv6, sbv7, sbv8, sbv9, sbv10;
    reg        sbd1, sbd2, sbd3, sbd4, sbd5, sbd6, sbd7, sbd8, sbd9, sbd10;   // pass B dual-issue flag
    reg [1:0]  sbj1, sbj2, sbj3, sbj4, sbj5, sbj6, sbj7, sbj8, sbj9, sbj10;   // 輸出在 word 裡的第幾個 byte
    reg        sbl1, sbl2, sbl3, sbl4, sbl5, sbl6, sbl7, sbl8, sbl9, sbl10;   // 最後一個元素
    reg [7:0]  sb_d, sb_d1;
    reg [30:0] sb_sc3, sb_sc4, sb_sc5;
    reg [4:0]  sb_ex3, sb_ex4, sb_ex5, sb_ex6, sb_ex7, sb_ex8, sb_ex9;
    reg        sb_r_nz9;
    reg [4:0]  sb_rshift_m1_9;
    reg [31:0] sb_e, sb_e1, sb_e_r, sb_e1_r;
    reg [31:0] sb_r, sb_r1;
    reg [23:0] sres;

    // Lookup tables and per-row parameters
    reg [31:0] sm_expT  [0:255], sm_expT_b [0:255];
    reg [31:0] sm_accT  [0:255], sm_accT_b [0:255];
    reg [7:0]  max_mem  [0:1023];
    reg [31:0] sum_mem  [0:1023];
    reg [35:0] sp_mem   [0:1023];   // {exponent[4:0], scale[30:0]}
    reg [31:0] sum_q;
    reg [7:0]  pm1_max, pm2_max;
    reg [35:0] pm1_sp, pm2_sp;

    wire sm_cmd = npu_cmd && (funct3_i[2:0] == F3_SMX);
    wire sa_go  = sa_active && !sa_max_wait && a_ok;
    wire sb_go  = sb_active && (vf_cnt < 7'd48);   // 64-entry FIFO keeps >= 16 slots headroom for WB bursts

    // Pass A step size: 1..4 bytes within the current word for max, 1..2 bytes for sum.
    wire        sa_rem_ge2 = sa_rem_ge2_r;
    wire        sa_rem_ge4 = sa_rem_ge4_r;
    wire [2:0]  sa_wrem    = 3'd4 - {1'b0, sm_ba[1:0]};
    wire [2:0]  sa_mstep   = (!sa_rem_ge4 && ({1'b0, sm_c_rem[1:0]} < sa_wrem)) ? {1'b0, sm_c_rem[1:0]} : sa_wrem;
    wire        sa_sdual   = sa_rem_ge2 && (sm_ba[1:0] != 2'd3);
    wire [2:0]  sa_step    = sm_ph ? (sa_sdual ? 3'd2 : 3'd1) : sa_mstep;
    wire        sa_last    = sa_rem_hi_z_r && (sm_c_rem[2:0] == sa_step);

    // Pass B step size: 1..2 bytes when both lie in the same X_mem word and align to even output byte.
    wire        sb_dual    = sa_rem_ge2 && (sm_ba[1:0] != 2'd3) &&
                             (sm_pad4 ? !sm_c[0] : !sm_ob[0]);
    wire [1:0]  sb_step    = sb_dual ? 2'd2 : 2'd1;
    wire        sb_row_end = sb_rem_hi_z_r && (sm_c_rem[1:0] == sb_step);
    wire [14:0] sm_ba_wp1  = sm_ba[16:2] + 15'd1;
    wire        sa_ba_inc  = ({1'b0, sm_ba[1:0]} + sa_step == 3'd4);
    wire        sb_ba_inc  = ({1'b0, sm_ba[1:0]} + {1'b0, sb_step} == 3'd4);

    wire signed [7:0] sm_b0  = xr2[{sas2, 3'b000} +: 8];
    wire signed [7:0] sm_b1  = xr2[{(sas2 + 2'd1), 3'b000} +: 8];
    wire signed [7:0] sm_m0  = sa_be2[0] ? $signed(xr2[7:0])   : 8'sh80;
    wire signed [7:0] sm_m1  = sa_be2[1] ? $signed(xr2[15:8])  : 8'sh80;
    wire signed [7:0] sm_m2  = sa_be2[2] ? $signed(xr2[23:16]) : 8'sh80;
    wire signed [7:0] sm_m3  = sa_be2[3] ? $signed(xr2[31:24]) : 8'sh80;
    wire signed [7:0] mx_01  = (sm_m1 > sm_m0) ? sm_m1 : sm_m0;
    wire signed [7:0] mx_23  = (sm_m3 > sm_m2) ? sm_m3 : sm_m2;
    wire signed [7:0] mx_123 = (mx_23_r > mx_01_r) ? mx_23_r : mx_01_r;
    wire signed [7:0] mx_cur = saf_m ? 8'sh80 : sm_mx;
    wire signed [7:0] mx_new = (mx_123 > mx_cur) ? mx_123 : mx_cur;
    wire signed [7:0] sb_b   = xr2[{sb_rj2, 3'b000} +: 8];
    wire signed [7:0] sb_b1  = xr2[{(sb_rj2 + 2'd1), 3'b000} +: 8];

    always @(posedge clk) begin
        // Table and per-row parameter writes (decoupled from cmd_ok since SET_TAB/SET_ROW always have cmd_ok == 1)
        if (sm_set_cmd && rs1_i[31:28] == 4'd5 && !rs1_i[8]) begin
            sm_expT[rs1_i[7:0]]   <= rs2_i;
            sm_expT_b[rs1_i[7:0]] <= rs2_i;
        end
        if (sm_set_cmd && rs1_i[31:28] == 4'd5 &&  rs1_i[8]) begin
            sm_accT[rs1_i[7:0]]   <= rs2_i;
            sm_accT_b[rs1_i[7:0]] <= rs2_i;
        end
        if (sm_set_cmd && rs1_i[31:28] == 4'd3) sp_mem[rs1_i[9:0]] <= {rs1_i[20:16], rs2_i[30:0]};
        sum_q <= sum_mem[sm_rd_r[9:0]];

        // ---- pass A ----
        sap2 <= sap1;  saf2 <= saf1;  sal2 <= sal1;  sas2 <= sas1;  sar2 <= sar1;  sa_be2 <= sa_be1;  sad2 <= sad1;
        saf3 <= saf2;  sal3 <= sal2;  sar3 <= sar2;  sad3 <= sad2;
        saf4 <= saf3;  sal4 <= sal3;  sar4 <= sar3;  sad4 <= sad3;
        sal5 <= sal4;  sar5 <= sar4;
        // 2a: register pair maxes; 2b: merge into sm_mx; 2c: write max_mem (zero extra cycles for sum phase)
        mx_01_r <= mx_01;
        mx_23_r <= mx_23;
        saf_m   <= saf2;
        sar_m   <= sar2;
        sar_m2  <= sar_m;
        if (sam_v) sm_mx <= mx_new;
        if (sa_mx_wr) max_mem[sar_m2] <= sm_mx;
        sa_d  <= sm_mx - sm_b0;
        sa_d1 <= sm_mx - sm_b1;
        // 3, 4: lookup and accumulate
        sa_e  <= sm_accT[sa_d];
        sa_e1 <= sm_accT_b[sa_d1];
        if (sav4) sa_acc <= (saf4 ? 32'd0 : sa_acc) + sa_e + (sad4 ? sa_e1 : 32'd0);
        // 5
        if (sav5 && sal5) sum_mem[sar5] <= sa_acc;

        // ---- pass B ----
        pm1_max <= max_mem[sm_r[9:0]];
        pm1_sp  <= sp_mem[sm_r[9:0]];
        pm2_max <= pm1_max;
        pm2_sp  <= pm1_sp;
        sbj2 <= sbj1;  sbj3 <= sbj2;  sbj4 <= sbj3;  sbj5 <= sbj4;  sbj6 <= sbj5;  sbj7 <= sbj6;  sbj8 <= sbj7;  sbj9 <= sbj8;  sbj10 <= sbj9;
        sbd2 <= sbd1;  sbd3 <= sbd2;  sbd4 <= sbd3;  sbd5 <= sbd4;  sbd6 <= sbd5;  sbd7 <= sbd6;  sbd8 <= sbd7;  sbd9 <= sbd8;  sbd10 <= sbd9;
        sb_rj2 <= sb_rj1;
        sbl2 <= sbl1;  sbl3 <= sbl2;  sbl4 <= sbl3;  sbl5 <= sbl4;  sbl6 <= sbl5;  sbl7 <= sbl6;  sbl8 <= sbl7;  sbl9 <= sbl8;  sbl10 <= sbl9;
        // 2
        sb_d   <= pm2_max - sb_b;
        sb_d1  <= pm2_max - sb_b1;
        sb_sc3 <= pm2_sp[30:0];
        sb_ex3 <= pm2_sp[35:31];
        // 3: BRAM lookup
        sb_e   <= sm_expT[sb_d];
        sb_e1  <= sm_expT_b[sb_d1];
        sb_sc4 <= sb_sc3;
        sb_ex4 <= sb_ex3;
        // 4: output reg (absorbs into RAMB18E1 DOA_REG=1)
        sb_e_r  <= sb_e;
        sb_e1_r <= sb_e1;
        sb_sc5  <= sb_sc4;
        sb_ex5  <= sb_ex4;
        // 5..8: multiply uses shared 4-stage npu_mul32_qph; track exponent alongside.
        sb_ex6         <= sb_ex5;
        sb_ex7         <= sb_ex6;
        sb_ex8         <= sb_ex7;
        sb_ex9         <= sb_ex8;
        sb_r_nz9       <= (sb_ex8 != 5'd0);
        sb_rshift_m1_9 <= (sb_ex8 == 5'd0) ? 5'd0 : (sb_ex8 - 5'd1);
        // 9：h = (p + 2^30) >> 31；RoundingDivideByPOT(h, exponent)（h ≥ 0 -> bit ex-1）
        begin : smx_rdbp
            reg [31:0] h, h1;
            h     = {1'b0, qph[2][30:0]};
            sb_r  <= (h >> sb_ex9)  + ((sb_r_nz9 && h[sb_rshift_m1_9])  ? 32'd1 : 32'd0);
            h1    = {1'b0, qph[3][30:0]};
            sb_r1 <= (h1 >> sb_ex9) + ((sb_r_nz9 && h1[sb_rshift_m1_9]) ? 32'd1 : 32'd0);
        end
        // 10：打包
        if (sbv10 && !s_push) begin
            if (sbd10) sres[15:0] <= {s_o1, s_o};
            else       sres[sbj10*8 +: 8] <= s_o;
        end
    end

    // 10：-128、clamp（sb_r in [0, 2^31-1]：>= 256 clamps to 127; 0..255 minus 128 flips bit 7）
    wire [7:0]  s_o  = (|sb_r[31:8])  ? 8'd127 : {~sb_r[7],  sb_r[6:0]};
    wire [7:0]  s_o1 = (|sb_r1[31:8]) ? 8'd127 : {~sb_r1[7], sb_r1[6:0]};
    assign s_push = sbv10 && ((sbd10 ? (sbj10 == 2'd2) : (sbj10 == 2'd3)) || sbl10);
    assign s_word = sbd10 ? ((sbj10 == 2'd0) ? {sm_fill, sm_fill, s_o1, s_o} : {s_o1, s_o, sres[15:0]}) :
                    (sbj10 == 2'd0) ? {sm_fill, sm_fill, sm_fill, s_o} :
                    (sbj10 == 2'd1) ? {sm_fill, sm_fill, s_o, sres[7:0]} :
                    (sbj10 == 2'd2) ? {sm_fill, s_o, sres[15:0]} : {s_o, sres[23:0]};

    // Shared 32x32 pipelined multipliers (no reset so Vivado absorbs qp/qp2 into DSP48E1 MREG/PREG).
    // Mutually exclusive across QSTART (qv3), SMX (sbv5), LayerNorm tail (v_ln), and non-LN VEC.
    // Pre-register 4-way mode select for sh_a2/sh_a3 and pre-register sh_b2/sh_b3 directly
    // 1 cycle early (using sb_sc4, lb_m, q_mult) to keep DSP inputs off LUT5 select paths.
    wire [1:0] sh23_sel_next = qv3 ? 2'd3 : (sbv4 ? 2'd2 : (v_ln_r ? 2'd1 : 2'd0));
    (* max_fanout = 8, equivalent_register_removal = "no" *) reg [1:0] sh23_sel_a2, sh23_sel_a3;
    always @(posedge clk or negedge npu_rst_n_r) begin
        if (!npu_rst_n_r) begin
            sh23_sel_a2 <= 2'd0;
            sh23_sel_a3 <= 2'd0;
        end else begin
            sh23_sel_a2 <= sh23_sel_next;
            sh23_sel_a3 <= sh23_sel_next;
        end
    end

    (* equivalent_register_removal = "no" *) reg signed [31:0] sh_b2_r, sh_b3_r;
    always @(posedge clk) begin
        sh_b2_r <= qv3 ? q_mult : (sbv4 ? {1'b0, sb_sc4} : (v_ln_r ? lb_m : q_mult));
        sh_b3_r <= qv3 ? q_mult : (sbv4 ? {1'b0, sb_sc4} : (v_ln_r ? lb_m : q_mult));
    end
    // Shift amount for units 2 and 3 (LayerNorm's bb or QSTART / VEC), delayed to the
    // multiplier's last stage like the operands selected above.
    reg        sh_ln0, sh_ln1;
    reg [4:0]  sh_r23;
    always @(posedge clk) begin
        sh_ln0 <= !qv3 && v_ln_r;
        sh_ln1 <= sh_ln0;
        sh_r23 <= sh_ln1 ? lb_r : q_right;
    end

    wire signed [31:0] sh_a0 = {qv4_a0_hi ? qa[0][31:16] : va2[31:16],
                                qv4_a0_lo ? qa[0][15:0]  : va2[15:0]};
    wire signed [31:0] sh_a1 = {qv4_a1_hi ? qa[1][31:16] : va2_1[31:16],
                                qv4_a1_lo ? qa[1][15:0]  : va2_1[15:0]};
    wire signed [31:0] sh_a2 = (sh23_sel_a2 == 2'd3) ? qa[2] :
                               (sh23_sel_a2 == 2'd2) ? {1'b0, sb_e_r[30:0]} :
                               (sh23_sel_a2 == 2'd1) ? ln_ba17 : va2_2;
    wire signed [31:0] sh_a3 = (sh23_sel_a3 == 2'd3) ? qa[3] :
                               (sh23_sel_a3 == 2'd2) ? {1'b0, sb_e1_r[30:0]} :
                               (sh23_sel_a3 == 2'd1) ? ln_ba17_1 : va2_3;
    wire [6:0] vf_cnt_next = vf_cnt + (v_push ? 7'd1 : 7'd0) - (v_pop ? 7'd1 : 7'd0);
    npu_mul32_qph u_qmul0 (.clk(clk), .a(sh_a0), .b(q_mult),  .sh(q_right), .qph(qph[0]), .qpc(qpc[0]), .qpg(qpg[0]), .qps(qps[0]));
    npu_mul32_qph u_qmul1 (.clk(clk), .a(sh_a1), .b(q_mult),  .sh(q_right), .qph(qph[1]), .qpc(qpc[1]), .qpg(qpg[1]), .qps(qps[1]));
    npu_mul32_qph u_qmul2 (.clk(clk), .a(sh_a2), .b(sh_b2_r), .sh(sh_r23), .qph(qph[2]), .qpc(qpc[2]), .qpg(qpg[2]), .qps(qps[2]));
    npu_mul32_qph u_qmul3 (.clk(clk), .a(sh_a3), .b(sh_b3_r), .sh(sh_r23), .qph(qph[3]), .qpc(qpc[3]), .qpg(qpg[3]), .qps(qps[3]));

    // 每條 lane 自己的 W_mem、乘法、累加、C_mem
    wire [31:0]        c_rd       [0:LANES-1];
    wire [31:0]        c_rd_rc    [0:LANES-1];
    wire [31:0]        c_rd_ext   [0:31];
    wire [31:0]        c_rd_rc_ext[0:31];
    wire [31:0]        q_csum_ext [0:31];
    wire signed [31:0] chan_ext   [0:31];
    genvar ge;
    generate
        for (ge = 0; ge < 32; ge = ge + 1) begin : g_ext
            assign c_rd_ext[ge]    = (ge < LANES) ? c_rd[ge] : 32'd0;
            assign c_rd_rc_ext[ge] = (ge < LANES) ? c_rd_rc[ge] : 32'd0;
            assign q_csum_ext[ge]  = (ge < LANES) ? {{15{q_csum[ge][16]}}, q_csum[ge]} :
                                     (ge == 31)   ? {{(32-LANES){1'b0}}, q_alive} : 32'd0;
            assign chan_ext[ge]    = (ge < LANES) ? chan[ge] : 32'sd0;
        end
    endgenerate

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : lane
            // 2 個 bank × 512 word，拆成偶數 / 奇數 word 各 2 × 256（一拍讀一對）
            reg [31:0] W_lo [0:511];
            reg [31:0] W_hi [0:511];
            reg [31:0] wl1, wh1, wl2, wh2;
            wire [63:0] w_use = onesw_r ? 64'h0101010101010101 : {wh2, wl2};
            wire signed [47:0] pp [0:3];
            reg signed [18:0] sa;         // a 列：4 組 DSP 的高位相加（每組 = 2 個乘積）
            reg        [17:0] sb;         // b 列：4 組 DSP 的低 16 bit 相加（含偏移）
            reg signed [31:0] acc_a, acc_b, hold_b;
            // C 的寫入：只有一個寫入敘述，位址 / 資料 / 致能都先存一拍，Vivado 才會推成 RAMB18
            reg        cw_en;
            reg  [8:0] cw_addr;
            reg [31:0] cw_data;
            reg [31:0] C_mem [0:511];     // 2 個 bank × 256 列（和原本一樣是 512 格，BRAM 數量不變）
            reg [31:0] c_q, c_q_rc;

            // 8 個 DSP48E1（4 組，每組 2 個串接）：每個 DSP 一個 k，同時算 a、b 兩列的乘積
            genvar j;
            for (j = 0; j < 4; j = j + 1) begin : dp
                npu_dsp_pair u (
                    .clk(clk),
                    .a0((g < 3)  ? xpk_0[j]     : (g < 6)  ? xpk_1[j]     : (g < 9)  ? xpk_2[j]     : (g < 12) ? xpk_3[j]     :
                        (g < 15) ? xpk_4[j]     : (g < 18) ? xpk_5[j]     : (g < 21) ? xpk_6[j]     : xpk_7[j]),     .b0(w_use[j*8 +: 8]),
                    .a1((g < 3)  ? xpk_0[j + 4] : (g < 6)  ? xpk_1[j + 4] : (g < 9)  ? xpk_2[j + 4] : (g < 12) ? xpk_3[j + 4] :
                        (g < 15) ? xpk_4[j + 4] : (g < 18) ? xpk_5[j + 4] : (g < 21) ? xpk_6[j + 4] : xpk_7[j + 4]), .b1(w_use[(j+4)*8 +: 8]),
                    .p(pp[j]));
            end

            wire        w_en_g   = (g < 4) ? ww_en_0   : (g < 8) ? ww_en_1   : (g < 12) ? ww_en_2   :
                                   (g < 16) ? ww_en_3  : (g < 20) ? ww_en_4  : ww_en_5;
            wire        w_wb_g   = (g < 4) ? ww_wb_0   : (g < 8) ? ww_wb_1   : (g < 12) ? ww_wb_2   :
                                   (g < 16) ? ww_wb_3  : (g < 20) ? ww_wb_4  : ww_wb_5;
            wire [4:0]  w_lane_g = (g < 4) ? ww_lane_0 : (g < 8) ? ww_lane_1 : (g < 12) ? ww_lane_2 :
                                   (g < 16) ? ww_lane_3 : (g < 20) ? ww_lane_4 : ww_lane_5;
            wire [8:0]  w_row_g  = (g < 4) ? ww_row_0  : (g < 8) ? ww_row_1  : (g < 12) ? ww_row_2  :
                                   (g < 16) ? ww_row_3  : (g < 20) ? ww_row_4  : ww_row_5;
            wire [31:0] w_data_g = (g < 4) ? ww_data_0 : (g < 8) ? ww_data_1 : (g < 12) ? ww_data_2 :
                                   (g < 16) ? ww_data_3 : (g < 20) ? ww_data_4 : ww_data_5;
            wire        w_gm_g   = (g < 4) ? ww_gm_0   : (g < 8) ? ww_gm_1   : (g < 12) ? ww_gm_2   :
                                   (g < 16) ? ww_gm_3   : (g < 20) ? ww_gm_4   : ww_gm_5;
            wire [7:0]  w_be_g   = (g < 4) ? ww_be_0   : (g < 8) ? ww_be_1   : (g < 12) ? ww_be_2   :
                                   (g < 16) ? ww_be_3   : (g < 20) ? ww_be_4   : ww_be_5;
            localparam [4:0] GL = g;
            wire        w_hit    = w_en_g && (w_lane_g[4:2] == GL[4:2]) && (w_gm_g || (w_lane_g[1:0] == GL[1:0]));
            wire [31:0] w_wd     = w_gm_g ? {4{w_data_g[(g % 4) * 8 +: 8]}} : w_data_g;
            integer     wbi;

            wire [7:0]  run_q_g  = (g < 4) ? run_q_0   : (g < 8) ? run_q_1   : (g < 12) ? run_q_2   :
                                   (g < 16) ? run_q_3   : (g < 20) ? run_q_4   : run_q_5;
            wire        l8_g     = l8_g_arr[g >> 1];
            wire        v8_l     = v8_g[g >> 1];

            always @(posedge clk) begin
                for (wbi = 0; wbi < 4; wbi = wbi + 1) begin
                    if (w_hit && w_be_g[wbi])     W_lo[{w_wb_g, w_row_g[8:1]}][wbi*8 +: 8] <= w_wd[wbi*8 +: 8];
                    if (w_hit && w_be_g[wbi + 4]) W_hi[{w_wb_g, w_row_g[8:1]}][wbi*8 +: 8] <= w_wd[wbi*8 +: 8];
                end
                wl1 <= W_lo[{run_wb, run_q_g}];
                wh1 <= W_hi[{run_wb, run_q_g}];
                wl2 <= wl1;
                wh2 <= wh1;

                // 第 7 拍：拆開 DSP 的結果（P = A*2^16 + B + BETA，B + BETA 一定在 [0, 65535]）
                sa <= $signed(pp[0][32:16]) + $signed(pp[1][32:16]) + $signed(pp[2][32:16]) + $signed(pp[3][32:16]);
                sb <= pp[0][15:0] + pp[1][15:0] + pp[2][15:0] + pp[3][15:0];

                // 第 8 拍：累加（b 列從 binit 開始，抵銷 BETA）
                if (v7_g[g >> 1]) begin
                    acc_a <= (f7 ? 32'sd0 : acc_a) + sa;
                    acc_b <= (f7 ? binit_g[g >> 2] : acc_b) + $signed({14'd0, sb});
                end

                // 第 9 拍：選 a 列（第 10 拍寫 C）；第 10 拍：選 b 列（第 11 拍寫 C）
                // 兩列不會同時：dual 時 Kw_r ≥ 2，下一列最快 2 拍後才做完
                if (v8_l && l8_g) hold_b <= acc_b;
                cw_en   <= (v8_l && l8_g) || (v9 && l9 && vb9);
                cw_addr <= (v8_l && l8_g) ? {run_cb, m8[7:0]} : {run_cb, m9[7:1], 1'b1};
                cw_data <= (v8_l && l8_g) ? acc_a : hold_b;
                if (cw_en) C_mem[cw_addr] <= cw_data;

                // READ_C
                c_q    <= C_mem[{rc_b, rc_m[7:0]}];
                c_q_rc <= c_q;
            end
            assign c_rd[g]    = c_q;
            assign c_rd_rc[g] = c_q_rc;
        end
    endgenerate

    // ===================== 控制 =====================
    integer qi;
    // RUN 管線的標籤（v 以外）和每次 RUN 的常數：不接 reset（v 有 reset，只有 v = 1 時才會用到這些）
    // dual_r / run_inc / binit 只跟著 Kw_r：Kw_r 在 RUN 指令收下時設定，RS_IDLE → RS_RUN 至少晚一拍，RUN 中不變
    integer bi;
    wire [9:0] kw_m1_w = Kw_r - 10'd1;
    always @(posedge clk) begin
        dual_r  <= (Kw_r != 10'd1);
        run_inc <= (Kw_r != 10'd1) ? {5'd0, Kw_r, 1'b0} + 16'd2 : 16'd2;
        Kw_m1_r <= kw_m1_w[8:0];
        // 每拍 4 個 BETA，每列 Kw_r 拍：binit = -4 * BETA * Kw_r = Kw_r * 2^9 - Kw_r * 2^17
        for (bi = 0; bi < 6; bi = bi + 1)
            binit_g[bi] <= $signed({13'd0, Kw_r, 9'd0}) - $signed({5'd0, Kw_r, 17'd0});
        f1  <= (run_q == 9'd0);
        l1  <= (run_q == Kw_m1_r);
        oa1 <= ones_r && (run_m == M_r - 1'b1);
        ob1 <= ones_r && (run_m + 1'b1 == M_r - 1'b1);
        vb1 <= dual_r && (run_m + 1'b1 < M_r);
        m1  <= run_m;
        f2 <= f1;  l2 <= l1;  oa2 <= oa1;  ob2 <= ob1;  vb2 <= vb1;  m2 <= m1;
        f3 <= f2;  l3 <= l2;  vb3 <= vb2;  m3 <= m2;
        f4 <= f3;  l4 <= l3;  vb4 <= vb3;  m4 <= m3;
        f5 <= f4;  l5 <= l4;  vb5 <= vb4;  m5 <= m4;
        f6 <= f5;  l6 <= l5;  vb6 <= vb5;  m6 <= m5;
        f7 <= f6;  l7 <= l6;  vb7 <= vb6;  m7 <= m6;
                   l8 <= l7;  l8_g_arr <= {12{l7}};  vb8 <= vb7;  m8 <= m7;
                   l9 <= l8;  vb9 <= vb8;  m9 <= m8;
    end

    always @(posedge clk) begin
        bm_we <= set_cmd && (rs1_i[15:12] == 4'd12);
        bm_wa <= rs1_i[6:0];
        bm_wd <= rs2_i;
        if (bm_we && !bm_wa[6]) bm[bm_wa[5:0]] <= bm_wd;
        if (bm_we &&  bm_wa[6]) xc_last <= bm_wd[8:0];
        p0_d <= M_AXI_RDATA;
        p0_m <= bm_nib;
        {p1_n, p1_d} <= squeeze(p0_d, p0_m);
        // the bytes above pk_b's pk_n valid ones are 0, so the padding can be OR-ed in
        pk_d <= p1_v ? pk_mg[31:0]
              : fl1  ? {8'h80, (pk_n == 2'd3) ? pk_b[23:16] : 8'h80, pk_n[1] ? pk_b[15:8] : 8'h80, pk_b[7:0]}
                     : 32'h80808080;
    end

    (* use_dsp = "no" *) wire [14:0] load_w_words = ld_Kw * ld_lanes;

    always @(posedge clk or negedge npu_rst_n_r) begin
        if (!npu_rst_n_r) begin
            state <= S_IDLE;  npu_state_idle_r <= 1'b1;  npu_state_vpop_r <= 1'b0;  npu_done_r <= 1'b0;  npu_out_r <= 32'd0;
            M_AXI_ARADDR <= 32'd0;  M_AXI_ARVALID <= 1'b0;
            M_AXI_AWADDR <= 32'd0;  M_AXI_AWVALID <= 1'b0;
            M_AXI_WDATA  <= 32'd0;  M_AXI_WVALID  <= 1'b0;  M_AXI_WLAST <= 1'b0;
            wb_state <= WB_IDLE;  wb_en <= 1'b0;  wb_active <= 1'b0;
            wb_addr <= 32'd0;  wb_cur_addr <= 32'd0;  wb_row_base <= 32'd0;
            wb_stride <= 16'd0;  wb_row_words <= 17'd0;  wb_rleft <= 17'd0;
            wb_rows <= 10'd0;  wb_rows_left <= 10'd0;
            wb_beats <= 5'd0;  wb_bleft <= 5'd0;  wb_plan_r <= 5'd0;  wb_plan_vld <= 1'b0;  wb_ost <= 3'd0;
            to_X <= 1'b0;  to_B <= 1'b0;  rd_left <= 17'd0;  burst_beats <= 9'd0;
            v_kind <= 3'd0;  v_is_mul_r <= 4'd0;  v_ln_r <= 1'b0;  v_Ha <= 17'd1;  v_Pa <= 17'd1;  v_Hb <= 17'd1;  v_Pb <= 17'd1;
            v_rlen_ok4_r <= 1'b1;  v_rlen_ok2_r <= 1'b1;  va_p1_r <= 1'b1;  va_h1_r <= 1'b1;  vb_p1_r <= 1'b1;  vb_h1_r <= 1'b1;
            v_ha <= 17'd0;  v_ha_rem <= 17'd1;  v_pa <= 18'd0;  v_pa_rem <= 18'd1;
            v_hb <= 17'd0;  v_hb_rem <= 17'd1;  v_pb <= 17'd0;  v_pb_rem <= 17'd1;
            v_active <= 1'b0;  v_cnt <= 2'd0;  vf_wr <= 6'd0;  vf_rd <= 6'd0;  vf_cnt <= 7'd0;  vf_ne_r <= 1'b0;
            v_nof <= 1'b0;  v_keep <= 1'b0;  v_n <= 17'd0;  v_ecnt <= 17'd0;  v_rem <= 17'd0;  v_kw <= 14'd0;  v_lr <= 8'd0;
            v_rem_ge4_r <= 1'b0;  v_rem_ge2_r <= 1'b0;  v_rem_eq4_r <= 1'b0;  v_rem_eq2_r <= 1'b0;  v_rem_eq1_r <= 1'b0;
            v_rlen <= 17'd0;  v_rleft <= 17'd0;  v_row <= 9'd0;  v_racc <= 32'sd0;  vv12 <= 1'b0;  vd12 <= 1'b0;  vq12 <= 1'b0;
            vv1 <= 1'b0; vv2 <= 1'b0; vv3 <= 1'b0; vv4 <= 1'b0; vv5 <= 1'b0;
            vv6 <= 1'b0; vv7 <= 1'b0; vv8 <= 1'b0; vv9 <= 1'b0; vv10 <= 1'b0; vv11 <= 1'b0;  lnv <= 24'd0;  lnd <= 24'd0;  lnj <= 48'd0;
            q_cmd_rs1 <= 10'd0;  q_cmd_rs2 <= 3'd0;
            vd1_p <= 1'b0; vd2_p <= 1'b0; vd3_p <= 1'b0; vd4_p <= 1'b0; vd5_p <= 1'b0;
            vd6_p <= 1'b0; vd7_p <= 1'b0; vd8_p <= 1'b0; vd9_p <= 1'b0; vd10_p <= 1'b0; vd11_p <= 1'b0;
            vq1_p <= 1'b0; vq2_p <= 1'b0; vq3_p <= 1'b0; vq4_p <= 1'b0; vq5_p <= 1'b0;
            vq6_p <= 1'b0; vq7_p <= 1'b0; vq8_p <= 1'b0; vq9_p <= 1'b0; vq10_p <= 1'b0; vq11_p <= 1'b0;
            vj1 <= 2'd0; vj2 <= 2'd0; vj3 <= 2'd0; vj4 <= 2'd0; vj5 <= 2'd0;
            vj6 <= 2'd0; vj7 <= 2'd0; vj8 <= 2'd0; vj9 <= 2'd0; vj10 <= 2'd0; vj11 <= 2'd0;
            vsa1 <= 2'd0; vsa2 <= 2'd0; vsb1 <= 2'd0; vsb2 <= 2'd0;
            vsa1_1 <= 2'd0; vsa2_1 <= 2'd0; vsb1_1 <= 2'd0; vsb2_1 <= 2'd0;
            vsa1_2 <= 2'd0; vsa2_2 <= 2'd0; vsb1_2 <= 2'd0; vsb2_2 <= 2'd0;
            vsa1_3 <= 2'd0; vsa2_3 <= 2'd0; vsb1_3 <= 2'd0; vsb2_3 <= 2'd0;
            vres <= 32'd0;
            x_widx <= 16'd0;  x_widx_m2 <= 16'd0;  x_widx_ge2 <= 1'b0;  w_lane <= 5'd0;  w_row <= 9'd0;  Kw_r <= 10'd1;
            ld_state <= LD_IDLE;  ld_wb <= 1'b0;  ld_Kw <= 10'd1;  ld_lanes <= 5'd0;
            r_left <= 17'd0;  r_busy <= 1'b0;  ld_ost <= 2'd0;
            ld_g <= 1'b0;  xc_on <= 1'b0;  ld_hold <= 1'b0;  bm_i <= 9'd0;  g_nib <= 4'd0;  g_k <= 9'd0;  g_lastnib <= 1'b0;
            g_ost <= 4'd0;  g_i <= 11'd0;  g_tb <= 8'd0;  g_nw <= 8'd0;  g_base <= 32'd0;  run_base <= 8'd0;  q_alive <= {LANES{1'b0}};
            xs_cnt <= 2'd0;  xs_ok <= 1'b1;  p0_v <= 1'b0;  p1_v <= 1'b0;  p0_l <= 1'b0;  p1_l <= 1'b0;
            fl1 <= 1'b0;  fl2 <= 1'b0;  fl3 <= 1'b0;  fl4 <= 1'b0;  pk_we <= 1'b0;  pk_n <= 2'd0;  pk_b <= 24'd0;  pk_odd <= 1'b0;
            rs_state <= RS_IDLE;  run_pend <= 1'b0;  run_wb <= 1'b0;  run_cb <= 1'b0;
            rc_b <= 1'b0;  rc_csum <= 1'b0;  cmd_pend <= 1'b0;
            M_r <= 9'd0;  ones_r <= 1'b0;  onesw_r <= 1'b0;  run_m <= 9'd0;  run_q <= 9'd0;
            run_q_0 <= 8'd0;  run_q_1 <= 8'd0;  run_q_2 <= 8'd0;
            run_q_3 <= 8'd0;  run_q_4 <= 8'd0;  run_q_5 <= 8'd0;  run_xa <= 16'd0;
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0; v5 <= 1'b0;
            v6 <= 1'b0; v7 <= 1'b0; v7_g <= 12'd0; v8 <= 1'b0; v8_g <= 12'd0; v9 <= 1'b0;
            drain_cnt <= 4'd0;
            rc_m <= 9'd0;  rc_lane <= 5'd0;
            q_active <= 1'b0;  q_rows <= 9'd0;  q_m <= 9'd0;  q_groups <= 3'd0;  q_g <= 3'd0;
            qv1 <= 1'b0;  qv2 <= 1'b0;  qv3 <= 1'b0;  qv4 <= 1'b0;  qv5 <= 1'b0;  qv6 <= 1'b0;  qv7 <= 1'b0;  qg1 <= 3'd0;
            qv4_a0_lo <= 1'b0;  qv4_a0_hi <= 1'b0;  qv4_a1_lo <= 1'b0;  qv4_a1_hi <= 1'b0;
            qv8 <= 1'b0;  qv9 <= 1'b0;  qv10 <= 1'b0;  qv11 <= 1'b0;
            qg2 <= 3'd0;  qg3 <= 3'd0;  qg4 <= 3'd0;  qg5 <= 3'd0;  qg6 <= 3'd0;  qg7 <= 3'd0;  qg8 <= 3'd0;  qg9 <= 3'd0;  qg10 <= 3'd0;  qg11 <= 3'd0;
            q_lut_en <= 1'b0;
            q_mult <= 32'sd0;  q_left <= 5'd0;  q_right <= 5'd0;
            q_off <= 32'sd0;  q_min <= -32'sd128;  q_max <= 32'sd127;  row_en <= 1'b0;
            sa_active <= 1'b0;  sb_active <= 1'b0;  sm_pad4 <= 1'b0;  sm_padm <= 1'b0;  sm_in_pad4 <= 1'b0;  sm_ob <= 2'd0;  sm_L <= 9'd1;  sm_rows <= 11'd0;
            sm_ba <= 17'd0;  sm_rs <= 17'd0;  sm_rs_next <= 17'd0;  sm_c <= 9'd0;  sm_c_rem <= 9'd1;  sm_r <= 11'd0;  sm_ph <= 1'b0;
            sa_rem_ge2_r <= 1'b0;  sa_rem_ge4_r <= 1'b0;  sa_rem_hi_z_r <= 1'b1;  sb_rem_hi_z_r <= 1'b1;
            sm_done <= 11'd0;  sm_rd_r <= 11'd0;
            sav1 <= 1'b0; sav2 <= 1'b0; sav3 <= 1'b0; sav4 <= 1'b0; sav5 <= 1'b0;
            sam_v <= 1'b0; sa_max_wait <= 1'b0; sa_mx_wr1 <= 1'b0; sa_mx_wr <= 1'b0;
            sap1 <= 1'b0; saf1 <= 1'b0; sal1 <= 1'b0; sas1 <= 2'd0; sar1 <= 10'd0;
            sad1 <= 1'b0; sa_be1 <= 4'b0000;
            sbv1 <= 1'b0; sbv2 <= 1'b0; sbv3 <= 1'b0; sbv4 <= 1'b0; sbv5 <= 1'b0; sbv6 <= 1'b0; sbv7 <= 1'b0; sbv8 <= 1'b0; sbv9 <= 1'b0; sbv10 <= 1'b0;
            sbd1 <= 1'b0;
            sbj1 <= 2'd0; sbl1 <= 1'b0; sb_rj1 <= 2'd0;
            for (qi = 0; qi < LANES; qi = qi + 1) begin
                chan[qi]   <= 32'sd0;
                q_csum[qi] <= 17'sd0;
            end
            for (qi = 0; qi < 4; qi = qi + 1) begin
                q_c[qi] <= 32'sd0;  q_ch[qi] <= 32'sd0;
                qsum[qi] <= 32'sd0;  qa[qi] <= 32'sd0;  qr[qi] <= 32'sd0;
            end
        end else begin
            npu_done_r <= 1'b0;

            // ---- 管線標籤：每拍往下推一格（RUN 狀態機在 RS_RUN 才會送有效的）----
            // 只有 v（有效）接 reset；其他標籤只在 v = 1 時有意義，放在下面沒有 reset 的 always
            v1 <= (rs_state == RS_RUN);
            v2 <= v1;  v3 <= v2;  v4 <= v3;  v5 <= v4;
            v6 <= v5;  v7 <= v6;  v7_g <= {12{v6}};  v8 <= v7;  v8_g <= {12{v7}};  v9 <= v8;

            // VEC pipeline tags
            vv1  <= v_go;  vd1_p <= v_dual;  vq1_p <= v_quad;  vj1 <= v_cnt;
            vsa1 <= v_pa[1:0];  vsb1 <= v_pb[1:0];
            vsa1_1 <= vsa_b1;   vsb1_1 <= vsb_b1;
            vsa1_2 <= vsa_b2;   vsb1_2 <= vsb_b2;
            vsa1_3 <= vsa_b3;   vsb1_3 <= vsb_b3;
            vv2  <= vv1;   vd2_p <= vd1_p;   vq2_p <= vq1_p;   vj2 <= vj1;
            vsa2 <= vsa1;  vsb2 <= vsb1;
            vsa2_1 <= vsa1_1;  vsb2_1 <= vsb1_1;
            vsa2_2 <= vsa1_2;  vsb2_2 <= vsb1_2;
            vsa2_3 <= vsa1_3;  vsb2_3 <= vsb1_3;
            lnv  <= {lnv[22:0], vv1 && v_ln};
            lnd  <= {lnd[22:0], vd1_p};
            lnj  <= {lnj[45:0], vj1};
            vv3  <= v_ln ? lnv[23] : vv2;
            vd3_p <= v_ln ? lnd[23] : vd2_p;
            vq3_p <= v_ln ? 1'b0 : vq2_p;
            vj3  <= v_ln ? lnj[47:46] : vj2;
            vv4  <= vv3;  vd4_p <= vd3_p;  vq4_p <= vq3_p;  vj4 <= vj3;
            vv5  <= vv4;  vd5_p <= vd4_p;  vq5_p <= vq4_p;  vj5 <= vj4;
            vv6  <= vv5;  vd6_p <= vd5_p;  vq6_p <= vq5_p;  vj6 <= vj5;
            vv7  <= vv6;  vd7_p <= vd6_p;  vq7_p <= vq6_p;  vj7 <= vj6;
            vv8  <= vv7;  vd8_p <= vd7_p;  vq8_p <= vq7_p;  vj8 <= vj7;
            vv9  <= vv8;  vd9_p <= vd8_p;  vq9_p <= vq8_p;  vj9 <= vj8;
            vv10 <= vv9;  vd10_p <= vd9_p;  vq10_p <= vq9_p;  vj10 <= vj9;
            vv11 <= vv10; vd11_p <= vd10_p; vq11_p <= vq10_p; vj11 <= vj10;

            // VEC engine: issue 1, 2, or 4 elements per cycle and advance address generators.
            if (v_go) begin
                v_ha     <= v_quad ? v_ha_4     : (v_dual_raw ? v_ha_2     : (va_wrap ? 17'd0 : v_ha + 1'b1));
                v_ha_rem <= v_quad ? v_ha_rem_4 : (v_dual_raw ? v_ha_rem_2 : (va_wrap ? v_Ha  : v_ha_rem - 17'd1));
                v_pa     <= v_quad ? v_pa_4     : (v_dual_raw ? v_pa_2     : va_next);
                v_pa_rem <= v_quad ? v_pa_rem_4 : (v_dual_raw ? v_pa_rem_2 : va_rem_next);
                run_xa   <= v_next_xa;
                v_hb     <= v_quad ? v_hb_4     : (v_dual_raw ? v_hb_2     : (vb_wrap ? 17'd0 : v_hb + 1'b1));
                v_hb_rem <= v_quad ? v_hb_rem_4 : (v_dual_raw ? v_hb_rem_2 : (vb_wrap ? v_Hb  : v_hb_rem - 17'd1));
                v_pb     <= v_quad ? v_pb_4     : (v_dual_raw ? v_pb_2     : vb_next);
                v_pb_rem <= v_quad ? v_pb_rem_4 : (v_dual_raw ? v_pb_rem_2 : vb_rem_next);
                v_cnt    <= v_cnt + (v_quad ? 2'd0 : (v_dual ? 2'd2 : 2'd1));
                v_ecnt   <= v_ecnt + (v_quad ? 17'd4 : (v_dual ? 17'd2 : 17'd1));
                begin : vrem_upd
                    reg       v_rem_hi_z;
                    reg [3:0] rlo;
                    v_rem_hi_z  = (v_rem[16:4] == 13'd0);
                    rlo         = v_rem[3:0];
                    v_rem      <= v_rem - (v_quad ? 17'd4 : (v_dual ? 17'd2 : 17'd1));
                    v_rem_ge4_r <= v_quad ? (!v_rem_hi_z || rlo[3])        : v_dual ? (!v_rem_hi_z || (rlo >= 4'd6)) : (!v_rem_hi_z || (rlo >= 4'd5));
                    v_rem_ge2_r <= v_quad ? (!v_rem_hi_z || (rlo >= 4'd6)) : v_dual ? (!v_rem_hi_z || (rlo >= 4'd4)) : (!v_rem_hi_z || (rlo >= 4'd3));
                    v_rem_eq4_r <= v_rem_hi_z && (v_quad ? (rlo == 4'd8) : v_dual ? (rlo == 4'd6) : (rlo == 4'd5));
                    v_rem_eq2_r <= v_rem_hi_z && (v_quad ? (rlo == 4'd6) : v_dual ? (rlo == 4'd4) : (rlo == 4'd3));
                    v_rem_eq1_r <= v_rem_hi_z && (v_quad ? (rlo == 4'd5) : v_dual ? (rlo == 4'd3) : (rlo == 4'd2));
                end
                if ((v_nof || wb_active) && (v_quad ? v_rem_eq4_r : (v_dual ? v_rem_eq2_r : v_rem_eq1_r))) v_active <= 1'b0;
                if (v_dual ? (va_h1 ? (v_pa_rem == 18'd2) : (va_wrap2 && (v_pa_rem == 18'd1)))
                           : (va_wrap && (v_pa_rem == 18'd1)))
                    v_lr <= v_lr + 1'b1;   // a wrapped = next row (LayerNorm)
            end
            if (vv11 && !vq11_p) begin
                if (vd11_p) begin
                    if (vj11 == 2'd0) vres[15:0] <= {v_o1[7:0], v_o[7:0]};
                end else begin
                    vres[vj11*8 +: 8] <= v_o[7:0];
                end
            end
            // Row sum (stage 12)
            vv12   <= vv11 && (v_rlen != 17'd0);
            vd12   <= vd11_p;
            vq12   <= vq11_p;
            vo12   <= v_o[7:0];
            vo12_1 <= v_o1[7:0];
            vo12_2 <= v_o2[7:0];
            vo12_3 <= v_o3[7:0];
            if (vv12) begin
                if (v_rend) begin
                    v_rleft <= v_rlen;
                    v_racc <= 32'sd0;
                    if (!v_row[8]) v_row <= v_row + 1'b1;
                end else begin
                    v_rleft <= v_rleft - v_rstep;
                    v_racc <= v_rnext;
                end
            end

            // ===== QSTART 引擎：每拍送出一組 (m, g)；rc_m 永遠是「這拍要讀的列」=====
            if (q_go) begin
                if (q_g + 1'b1 == q_groups) begin
                    q_g  <= 3'd0;
                    q_m  <= q_m + 1'b1;
                    rc_m <= q_m + 1'b1;
                    if (q_m + 1'b1 == q_rows) q_active <= 1'b0;   // 最後一組送出了
                end else begin
                    q_g  <= q_g + 1'b1;
                end
            end
            qv1 <= q_go;  qg1 <= q_g;
            qv2 <= qv1;  qv3 <= qv2;  qv4 <= qv3;  qv5 <= qv4;  qv6 <= qv5;  qv7 <= qv6;  qv8 <= qv7;  qv9 <= qv8;  qv10 <= qv9;  qv11 <= qv10;
            qv4_a0_lo <= qv3;  qv4_a0_hi <= qv3;  qv4_a1_lo <= qv3;  qv4_a1_hi <= qv3;
            qg2 <= qg1;  qg3 <= qg2;  qg4 <= qg3;  qg5 <= qg4;  qg6 <= qg5;  qg7 <= qg6;  qg8 <= qg7;  qg9 <= qg8;  qg10 <= qg9;  qg11 <= qg10;
            if (q_push) begin
                for (qi = 0; qi < LANES; qi = qi + 1) begin
                    if (qg11 == qi[4:2]) begin
                        q_csum[qi] <= q_csum[qi] +
                                      {{9{q_word_lut[qi[1:0]*8 + 7]}}, q_word_lut[qi[1:0]*8 +: 8]};
                        if (q_word_lut[qi[1:0]*8 +: 8] != 8'h80) q_alive[qi] <= 1'b1;
                    end
                end
            end
            // 2a: mux C_mem and pre-add chan + row in parallel; 2b: final add; 2c: shift left.
            for (qi = 0; qi < 4; qi = qi + 1) begin
                q_c[qi]  <= $signed(c_rd_ext[{qg1, qi[1:0]}]);
                q_ch[qi] <= chan_ext[{qg1, qi[1:0]}] + (row_en ? row_q : 32'sd0);
            end
            for (qi = 0; qi < 4; qi = qi + 1)
                qsum[qi] <= q_c[qi] + q_ch[qi];
            for (qi = 0; qi < 4; qi = qi + 1)
                qa[qi] <= qsum[qi] <<< q_left;
            // 5：SaturatingRoundingDoublingHighMul = (a*m + 2^30) >> 31；RoundingDivideByPOT
            for (qi = 0; qi < 4; qi = qi + 1)
                qr[qi] <= rdbp_fine(qpc[qi], qpg[qi], qps[qi], qr_f[qi]);
            // ===== 指令在等資源 =====
            if (state == S_IDLE && NPU_start && !cmd_ok) cmd_pend <= 1'b1;
            if (npu_cmd) cmd_pend <= 1'b0;

            // ===== loader：AXI burst 讀，每段最多 256 個 word，切在 1KB 邊界 =====
            case (ld_state)
                LD_WMUL: begin
                    rd_left  <= {2'd0, load_w_words};
                    r_left   <= {2'd0, load_w_words};
                    r_busy   <= 1'b1;
                    ld_state <= LD_PREP;
                end
                LD_PREP: begin
                    burst_beats   <= plan_beats;
                    M_AXI_ARVALID <= 1'b1;
                    ld_state      <= LD_AR;
                end
                // Send the next burst address without waiting for this burst's data.
                LD_AR: if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                    M_AXI_ARVALID <= 1'b0;
                    if (rd_left > burst_beats) begin
                        rd_left      <= rd_left - burst_beats;
                        M_AXI_ARADDR <= M_AXI_ARADDR + {burst_beats, 2'b00};
                        ld_state     <= LD_NEXT;
                    end else begin
                        ld_state <= LD_IDLE;
                    end
                end
                // At most two bursts in flight.
                LD_NEXT: if (ld_ost != 2'd2) ld_state <= LD_PREP;
                // Gather: walk the bitmap, four columns per cycle where none is kept.
                LD_GLD: begin
                    g_nib <= bm_nib;  g_k <= bm_i;  g_lastnib <= (bm_i == 9'd511);  bm_i <= bm_i + 1'b1;
                    ld_state <= LD_GAR;
                end
                LD_GAR: begin
                    if (M_AXI_ARVALID && M_AXI_ARREADY) M_AXI_ARVALID <= 1'b0;
                    if (g_nib == 4'd0) begin
                        if (g_lastnib) ld_state <= LD_GEND;
                        else begin
                            g_nib <= bm_nib;  g_k <= bm_i;  g_lastnib <= (bm_i == 9'd511);  bm_i <= bm_i + 1'b1;
                        end
                    end else if (!M_AXI_ARVALID && !g_ost[3]) begin   // at most 8 bursts in flight
                        M_AXI_ARADDR  <= g_base + {12'd0, g_k, g_bit, 9'd0};
                        burst_beats   <= {1'b0, g_nw};
                        M_AXI_ARVALID <= 1'b1;
                        g_nib         <= g_nib & (g_nib - 4'd1);
                    end
                end
                LD_GEND: begin
                    if (M_AXI_ARVALID && M_AXI_ARREADY) M_AXI_ARVALID <= 1'b0;
                    if (!M_AXI_ARVALID && g_ost == 4'd0) begin
                        r_busy   <= 1'b0;
                        ld_g     <= 1'b0;
                        ld_hold  <= 1'b0;
                        ld_state <= LD_IDLE;
                    end
                end
                default: ;
            endcase
            // issued (ARVALID raised) minus finished
            g_ost <= g_ost + (ld_state == LD_GAR && g_nib != 4'd0 && !M_AXI_ARVALID && !g_ost[3])
                           - (ld_g && M_AXI_RVALID && M_AXI_RREADY && M_AXI_RLAST);
            if (M_AXI_RVALID && M_AXI_RREADY) begin
                if (to_X) begin
                    if (xc_on) bm_i <= (bm_i == xc_last) ? 9'd0 : bm_i + 1'b1;
                    else begin
                        x_widx     <= x_widx + 1'b1;
                        x_widx_ge2 <= (x_widx >= 16'd1);
                        x_widx_m2  <= (x_widx >= 16'd1) ? (x_widx - 16'd1) : 16'd0;
                    end
                end else if (ld_g) begin   // columns arrive in order; each lists lanes 0..23 of tile 0, 1, ...
                    if (M_AXI_RLAST) begin
                        g_i <= g_i + 1'b1;  g_tb <= 8'd0;  w_lane <= 5'd0;
                    end else if (w_lane == 5'd20) begin
                        g_tb <= g_tb + ld_Kw[7:0];  w_lane <= 5'd0;
                    end else begin
                        w_lane <= w_lane + 5'd4;
                    end
                end else if (w_row == ld_Kw - 1'b1) begin   // 這條 lane 滿了，換下一條
                    w_row  <= 9'd0;
                    w_lane <= w_lane + 1'b1;
                end else begin
                    w_row  <= w_row + 1'b1;
                end
                r_left <= r_left - 1'b1;
                if (r_left == 17'd1 && !ld_hold) r_busy <= 1'b0;
            end
            // ===== packing LOAD_X =====
            p0_v <= xc_on && M_AXI_RVALID && M_AXI_RREADY;
            p0_l <= (bm_i == xc_last);
            p1_v <= p0_v;
            p1_l <= p0_l;
            fl1  <= p1_v && p1_l;  fl2 <= fl1;  fl3 <= fl2;  fl4 <= fl3;
            if (xc_on && M_AXI_RVALID && M_AXI_RREADY && bm_i == xc_last) begin   // two free cycles for the padding, one spare
                xs_cnt <= 2'd2;  xs_ok <= 1'b0;
            end else if (xs_cnt != 2'd0) begin
                xs_cnt <= xs_cnt - 1'b1;
            end else begin
                xs_ok  <= 1'b1;
            end
            pk_we <= 1'b0;
            if (p1_v) begin
                pk_we <= pk_tn[2];
                pk_b  <= pk_tn[2] ? pk_mg[55:32] : pk_mg[23:0];
                pk_n  <= pk_tn[1:0];
                pk_odd <= pk_odd ^ pk_tn[2];
            end else if (fl1) begin          // end of row: finish the word ...
                pk_we <= (pk_n != 2'd0);
                pk_b  <= 24'd0;
                pk_n  <= 2'd0;
                pk_odd <= pk_odd ^ (pk_n != 2'd0);
            end else if (fl2) begin          // ... and the word pair
                pk_we  <= pk_odd;
                pk_odd <= 1'b0;
            end
            if (xc_on && pk_we) x_widx <= x_widx + 1'b1;
            if (xc_on && fl4 && r_left == 17'd0) begin
                r_busy  <= 1'b0;
                xc_on   <= 1'b0;
                ld_hold <= 1'b0;
            end
            ld_ost <= ld_ost + (M_AXI_ARVALID && M_AXI_ARREADY)
                             - (M_AXI_RVALID && M_AXI_RREADY && M_AXI_RLAST);

            // ===== RUN：要用的 W bank 載完就開始；每拍送一對 word 的位址（X[run_xa]、W[run_q]）=====
            case (rs_state)
                RS_IDLE: if (run_pend && !(ld_busy && !to_X && ld_wb == run_wb)) begin
                    run_pend <= 1'b0;
                    run_m    <= 9'd0;
                    run_q    <= 9'd0;
                    run_q_0  <= run_base; run_q_1  <= run_base; run_q_2  <= run_base;
                    run_q_3  <= run_base; run_q_4  <= run_base; run_q_5  <= run_base;
                    run_xa   <= 16'd0;
                    // b 列（第 m+1 列）從 A port 讀：位址 = a 列 + Kw（word）。RUN 時 loader 不寫 X，x_widx 空著
                    x_widx   <= {5'd0, Kw_r, 1'b0};
                    rs_state <= RS_RUN;
                end
                RS_RUN: begin
                    if (run_q == Kw_m1_r) begin
                        run_q  <= 9'd0;
                        run_q_0 <= run_base; run_q_1 <= run_base; run_q_2 <= run_base;
                        run_q_3 <= run_base; run_q_4 <= run_base; run_q_5 <= run_base;
                        // 換下一列（dual：跳過 b 列，下一對）
                        run_xa <= run_xa + run_inc;
                        x_widx <= x_widx + run_inc;
                        run_m  <= run_m + (dual_r ? 9'd2 : 9'd1);
                        if (run_m + (dual_r ? 10'd2 : 10'd1) >= {1'b0, M_r}) begin   // 最後一組送出去了
                            drain_cnt <= 4'd0;
                            rs_state  <= RS_DRAIN;
                        end
                    end else begin
                        run_q  <= run_q + 1'b1;
                        run_q_0 <= run_q_0 + 8'd1; run_q_1 <= run_q_1 + 8'd1; run_q_2 <= run_q_2 + 8'd1;
                        run_q_3 <= run_q_3 + 8'd1; run_q_4 <= run_q_4 + 8'd1; run_q_5 <= run_q_5 + 8'd1;
                        run_xa <= run_xa + 2'd2;   // 一拍一對 word（X_lo / X_hi 同一個位址）
                        x_widx <= x_widx + 2'd2;
                    end
                end
                // 最後一組：送出 → v8 選 a 列（下一拍寫）、v9 選 b 列（下一拍寫）；多等幾拍確定寫完
                RS_DRAIN: begin
                    drain_cnt <= drain_cnt + 1'b1;
                    if (drain_cnt == 4'd11) rs_state <= RS_IDLE;
                end
                default: rs_state <= RS_IDLE;
            endcase

            // ===== SMX: pipeline valid bits and pass A / pass B issue =====
            sav1 <= sa_go;
            sav2 <= sav1;  sav3 <= sav2 && sap2;  sav4 <= sav3;  sav5 <= sav4;
            sam_v     <= sav2 && !sap2;
            sa_mx_wr1 <= sav2 && !sap2 && sal2;
            sa_mx_wr  <= sa_mx_wr1;
            sbv1 <= sb_go;
            sbv2 <= sbv1;  sbv3 <= sbv2;  sbv4 <= sbv3;  sbv5 <= sbv4;  sbv6 <= sbv5;  sbv7 <= sbv6;  sbv8 <= sbv7;  sbv9 <= sbv8;  sbv10 <= sbv9;
            if (sav5 && sal5) sm_done <= sm_done + 1'b1;
            if (sa_max_wait) sa_max_wait <= 1'b0;
            if (sa_go) begin
                sap1 <= sm_ph;
                saf1 <= (sm_c == 9'd0);
                sal1 <= sa_last;
                sas1 <= sm_ba[1:0];
                sar1 <= sm_r[9:0];
                sa_be1[0] <= (sm_ba[1:0] == 2'd0);
                sa_be1[1] <= (sm_ba[1:0] <= 2'd1) && ({1'b0, sm_ba[1:0]} + sa_mstep > 3'd1);
                sa_be1[2] <= (sm_ba[1:0] <= 2'd2) && ({1'b0, sm_ba[1:0]} + sa_mstep > 3'd2);
                sa_be1[3] <= ({1'b0, sm_ba[1:0]} + sa_mstep == 3'd4);
                sad1 <= sm_ph && sa_sdual;
                if (sa_last) begin
                    sm_c          <= 9'd0;
                    sm_c_rem      <= sm_L;
                    sa_rem_ge2_r  <= |sm_L[8:1];
                    sa_rem_ge4_r  <= |sm_L[8:2];
                    sa_rem_hi_z_r <= !(|sm_L[8:3]);
                    sb_rem_hi_z_r <= !(|sm_L[8:2]);
                    if (!sm_ph) begin                 // max done -> 1-cycle wait for sm_mx reg, then restart row for sum
                        sm_ph       <= 1'b1;
                        sa_max_wait <= 1'b1;
                        sm_ba       <= sm_rs;
                        run_xa      <= {1'b0, sm_rs[16:2]};
                    end else begin                    // sum done -> next row
                        sm_ph      <= 1'b0;
                        sm_rs      <= sm_rs_next;
                        sm_rs_next <= sm_rs_next + {7'd0, sm_rstep};
                        sm_ba      <= sm_rs_next;
                        run_xa     <= {1'b0, sm_rs_next[16:2]};
                        sm_r       <= sm_r + 1'b1;
                        if (sm_r == sm_rows - 1'b1) sa_active <= 1'b0;
                    end
                end else begin
                    begin : sa_rem_upd
                        reg [8:0] sm_rem_n;
                        sm_rem_n       = sm_c_rem - {6'd0, sa_step};
                        sm_c_rem      <= sm_rem_n;
                        sa_rem_ge2_r  <= |sm_rem_n[8:1];
                        sa_rem_ge4_r  <= |sm_rem_n[8:2];
                        sa_rem_hi_z_r <= !(|sm_rem_n[8:3]);
                        sb_rem_hi_z_r <= !(|sm_rem_n[8:2]);
                    end
                    sm_c     <= sm_c + {6'd0, sa_step};
                    sm_ba    <= sm_ba + {14'd0, sa_step};
                    run_xa   <= {1'b0, sa_ba_inc ? sm_ba_wp1 : sm_ba[16:2]};
                end
            end
            if (sb_go) begin
                sbd1   <= sb_dual;
                sb_rj1 <= sm_ba[1:0];
                sbj1   <= sm_pad4 ? sm_c[1:0] : sm_ob;
                sm_ob  <= sm_ob + sb_step;
                sbl1   <= sm_pad4 ? sb_row_end : ((sm_r == sm_rows - 1'b1) && sb_row_end);
                if (sb_row_end) begin
                    sm_c          <= 9'd0;
                    sm_c_rem      <= sm_L;
                    sa_rem_ge2_r  <= |sm_L[8:1];
                    sa_rem_ge4_r  <= |sm_L[8:2];
                    sa_rem_hi_z_r <= !(|sm_L[8:3]);
                    sb_rem_hi_z_r <= !(|sm_L[8:2]);
                    sm_rs      <= sm_rs_next;
                    sm_rs_next <= sm_rs_next + {7'd0, sm_rstep};
                    sm_ba      <= sm_rs_next;
                    run_xa     <= {1'b0, sm_rs_next[16:2]};
                    sm_r       <= sm_r + 1'b1;
                    if (sm_r == sm_rows - 1'b1) sb_active <= 1'b0;
                end else begin
                    begin : sb_rem_upd
                        reg [8:0] sm_rem_n;
                        sm_rem_n       = sm_c_rem - {7'd0, sb_step};
                        sm_c_rem      <= sm_rem_n;
                        sa_rem_ge2_r  <= |sm_rem_n[8:1];
                        sa_rem_ge4_r  <= |sm_rem_n[8:2];
                        sa_rem_hi_z_r <= !(|sm_rem_n[8:3]);
                        sb_rem_hi_z_r <= !(|sm_rem_n[8:2]);
                    end
                    sm_c     <= sm_c + {7'd0, sb_step};
                    sm_ba    <= sm_ba + {15'd0, sb_step};
                    run_xa   <= {1'b0, sb_ba_inc ? sm_ba_wp1 : sm_ba[16:2]};
                end
            end

            if (v_push) vf_wr <= vf_wr + 1'b1;
            if (v_pop)  vf_rd <= vf_rd + 1'b1;
            vf_cnt  <= vf_cnt_next;
            vf_ne_r <= (vf_cnt_next != 7'd0);
            if (v_wdone && v_keep) v_kw <= v_kw + 1'b1;

            // Dedicated SET decode bypasses cmd_ok to decouple register CEs.
            if (set_cmd) begin
                if (set_chan_en && rs1_i[4:0] < LANES) chan[rs1_i[4:0]] <= rs2_i;
                if (rs1_i[15:12] == 4'd2) begin
                    case (rs1_i[2:0])
                        3'd0: q_mult <= rs2_i;
                        3'd1: begin   // shift: positive = left, negative = right
                            q_left  <= rs2_i[31] ? 5'd0 : rs2_i[4:0];
                            q_right <= rs2_i[31] ? (5'd0 - rs2_i[4:0]) : 5'd0;
                        end
                        3'd2: q_off  <= rs2_i;
                        3'd3: q_min  <= rs2_i;
                        3'd4: q_max  <= rs2_i;
                        3'd5: row_en   <= rs2_i[0];
                        3'd6: q_lut_en <= rs2_i[0];
                        default: ;
                    endcase
                end
                if (rs1_i[15:12] == 4'd5) begin
                    case (rs1_i[2:0])
                        3'd0: begin v_kind <= rs2_i[2:0]; v_ln_r <= (rs2_i[2:0] == 3'd4); v_is_mul_r <= {4{(rs2_i[2:0] == 3'd2)}}; end
                        3'd1: v_Ha   <= rs2_i[16:0];
                        3'd2: v_Pa   <= rs2_i[16:0];
                        3'd3: v_Hb   <= rs2_i[16:0];
                        3'd4: v_Pb   <= rs2_i[16:0];
                        3'd5: v_rlen <= rs2_i[16:0];
                        3'd6: begin v_nof <= rs2_i[0]; v_keep <= rs2_i[1]; end
                        default: v_n <= rs2_i[16:0];
                    endcase
                end
                if (rs1_i[15:12] == 4'd10) begin
                    case (rs1_i[1:0])
                        2'd0: wb_addr      <= rs2_i;
                        2'd1: wb_stride    <= rs2_i[15:0];
                        2'd2: wb_row_words <= rs2_i[16:0];
                        2'd3: begin
                            wb_rows <= rs2_i[9:0];
                            wb_en   <= (rs2_i[9:0] != 10'd0);
                        end
                    endcase
                end
                if (!funct7_i[0]) npu_done_r <= 1'b1;
            end

            // ===== AXI4 burst writeback engine =====
            wb_ost <= wb_ost + (M_AXI_AWVALID && M_AXI_AWREADY ? 3'd1 : 3'd0)
                             - (M_AXI_BVALID  && M_AXI_BREADY  ? 3'd1 : 3'd0);
            case (wb_state)
                WB_IDLE: begin
                    if (wb_active && (wb_rows_left != 10'd0) && (wb_rleft != 17'd0)) begin
                        if (!wb_plan_vld) begin
                            wb_plan_r   <= wb_plan;
                            wb_plan_vld <= 1'b1;
                        end else if ((vf_cnt >= {2'd0, wb_plan_r}) && (wb_ost < 3'd4)) begin
                            M_AXI_AWADDR  <= wb_cur_addr;
                            wb_beats      <= wb_plan_r;
                            wb_bleft      <= wb_plan_r;
                            M_AXI_AWVALID <= 1'b1;
                            wb_plan_vld   <= 1'b0;
                            wb_state      <= WB_AW;
                        end
                    end else begin
                        wb_plan_vld <= 1'b0;
                    end
                end
                WB_AW: if (M_AXI_AWVALID && M_AXI_AWREADY) begin
                    M_AXI_AWVALID <= 1'b0;
                    M_AXI_WDATA   <= vfifo[vf_rd];
                    M_AXI_WVALID  <= 1'b1;
                    M_AXI_WLAST   <= (wb_bleft == 5'd1);
                    wb_bleft      <= wb_bleft - 1'b1;
                    wb_state      <= WB_W;
                end
                WB_W: if (M_AXI_WVALID && M_AXI_WREADY) begin
                    if (M_AXI_WLAST) begin
                        M_AXI_WVALID <= 1'b0;
                        M_AXI_WLAST  <= 1'b0;
                        wb_state     <= WB_IDLE;
                        if (wb_rleft > {12'd0, wb_beats}) begin
                            wb_rleft    <= wb_rleft - {12'd0, wb_beats};
                            wb_cur_addr <= wb_cur_addr + {25'd0, wb_beats, 2'b00};
                        end else if (wb_rows_left == 10'd1) begin
                            wb_rows_left <= 10'd0;
                            wb_active    <= 1'b0;
                            wb_en        <= 1'b0;
                        end else begin
                            wb_rows_left <= wb_rows_left - 1'b1;
                            wb_row_base  <= wb_row_base + {16'd0, wb_stride};
                            wb_cur_addr  <= wb_row_base + {16'd0, wb_stride};
                            wb_rleft     <= wb_row_words;
                        end
                    end else begin
                        M_AXI_WDATA <= vfifo[vf_rd];
                        M_AXI_WLAST <= (wb_bleft == 5'd1);
                        wb_bleft    <= wb_bleft - 1'b1;
                    end
                end
                default: wb_state <= WB_IDLE;
            endcase

            // Dedicated F3_LOAD_X and F3_RUN decode bypasses cmd_ok to decouple rd_left/run CEs from rs1_i.
            if (load_x_cmd) begin
                M_AXI_ARADDR <= rs1_i;
                rd_left      <= rs2_i[16:0];
                r_left       <= rs2_i[16:0];
                r_busy       <= (rs2_i[16:0] != 17'd0);
                to_X         <= 1'b1;
                to_B         <= rs2_i[31];
                xc_on        <= rs2_i[29];
                ld_hold      <= rs2_i[29];
                bm_i         <= 9'd0;
                x_widx       <= 16'd0;
                x_widx_m2    <= 16'd0;
                x_widx_ge2   <= 1'b0;
                if (rs2_i[16:0] != 17'd0) ld_state <= LD_PREP;
                if (rs2_i[16:0] == 17'd0 || rs2_i[30]) npu_done_r <= 1'b1;
                else begin
                    state            <= S_LDWAIT;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end
            end
            if (run_cmd) begin
                M_r        <= rs1_i[8:0] + rs1_i[16];
                ones_r     <= rs1_i[16];
                onesw_r    <= rs1_i[17];
                run_wb     <= rs1_i[18];
                run_cb     <= rs1_i[19];
                run_base   <= rs2_i[23:16];
                Kw_r       <= {1'b0, rs2_i[9:1]};
                run_pend   <= !(rs2_i[9:1] == 9'd0 || (rs1_i[8:0] + rs1_i[16]) == 9'd0);
                npu_done_r <= 1'b1;
            end
            if (vread_slow_cmd) begin
                npu_out_r  <= vfifo[vf_rd];
                npu_done_r <= 1'b1;
            end
            if (rsum_cmd) begin
                npu_out_r  <= rsum_mem[rs2_i[7:0]];
                npu_done_r <= 1'b1;
            end

            // Decouple F3_VEC READ -> S_VPOP from cmd_ok (READ always has cmd_ok == 1).
            if ((state == S_IDLE) && (NPU_start || cmd_pend) && (cf3 == F3_VEC) &&
                (funct7_i[0] || (rs1_i[1:0] == 2'd1)) && (vf_cnt == 7'd0)) begin
                state            <= S_VPOP;
                npu_state_idle_r <= 1'b0;
                npu_state_vpop_r <= 1'b1;
            end
            case (state)
                S_IDLE: if (npu_cmd) begin
                    case (funct3_i[2:0])
                        F3_LOAD_X: ;   // handled above via load_x_cmd
                        F3_LOAD_W: begin   // async: load into W bank rs2[24]
                            M_AXI_ARADDR <= rs1_i;
                            ld_Kw        <= rs2_i[9:0];
                            ld_lanes     <= rs2_i[20:16];
                            ld_wb        <= rs2_i[24];
                            r_busy       <= 1'b0;
                            to_X         <= 1'b0;
                            w_lane       <= 5'd0;
                            w_row        <= 9'd0;
                            ld_g         <= rs2_i[31];
                            ld_hold      <= rs2_i[31];
                            g_base       <= rs1_i;
                            g_nw         <= rs2_i[23:16];
                            g_i          <= 11'd0;
                            g_tb         <= 8'd0;
                            bm_i         <= 9'd0;
                            if (rs2_i[31]) begin
                                r_busy   <= 1'b1;
                                ld_state <= LD_GLD;
                            end else if (rs2_i[9:0] != 10'd0 && rs2_i[20:16] != 5'd0) ld_state <= LD_WMUL;
                            npu_done_r   <= 1'b1;
                        end
                        F3_RUN: ;      // handled above via run_cmd
                        F3_READ_C: begin
                            rc_m         <= rs1_i[8:0];
                            rc_b         <= rs1_i[9];
                            rc_csum      <= rs1_i[10];
                            rc_lane          <= rs2_i[4:0];
                            state            <= S_RC1;
                            npu_state_idle_r <= 1'b0;
                            npu_state_vpop_r <= 1'b0;
                        end
                        F3_READ_Q: begin   // QSTART: latch operands and init on next cycle off state
                            q_cmd_rs1        <= rs1_i[9:0];
                            q_cmd_rs2        <= rs2_i[2:0];
                            state            <= S_QSTART;
                            npu_state_idle_r <= 1'b0;
                            npu_state_vpop_r <= 1'b0;
                        end
                        F3_SET: ;
                        F3_VEC: begin
                            if (funct7_i[0] || rs1_i[1:0] == 2'd1) begin   // READ handled above
                            end else case (rs1_i[1:0])
                                2'd0: begin
                                    state            <= S_VSTART;   // START: init VEC/WB regs on next cycle off registered state
                                    npu_state_idle_r <= 1'b0;
                                    npu_state_vpop_r <= 1'b0;
                                end
                                2'd3: ;   // handled above via rsum_cmd
                                default: begin           // STOP
                                    if (!(v_nof || wb_active)) v_active  <= 1'b0;
                                    if (!wb_active)            q_active  <= 1'b0;
                                    sa_active                            <= 1'b0;
                                    if (!wb_active)            sb_active <= 1'b0;
                                    state            <= S_VDRAIN;
                                    npu_state_idle_r <= 1'b0;
                                    npu_state_vpop_r <= 1'b0;
                                end
                            endcase
                        end
                        F3_SMX: begin
                            case (rs1_i[31:28])
                                4'd1: begin   // START_A: capture params, init pointers on next cycle off state
                                    sm_L             <= rs1_i[8:0];
                                    sm_in_pad4       <= rs1_i[24];
                                    sm_rows          <= rs2_i[10:0];
                                    state            <= S_SMSTART_A;
                                    npu_state_idle_r <= 1'b0;
                                    npu_state_vpop_r <= 1'b0;
                                end
                                4'd2: begin   // READ_SUM
                                    sm_rd_r          <= rs2_i[10:0];
                                    state            <= S_SMRD1;
                                    npu_state_idle_r <= 1'b0;
                                    npu_state_vpop_r <= 1'b0;
                                end
                                4'd4: begin   // START_B: capture pad4, init pointers/WB on next cycle off state
                                    sm_pad4          <= rs1_i[0];
                                    sm_padm          <= rs1_i[1];
                                    state            <= S_SMSTART_B;
                                    npu_state_idle_r <= 1'b0;
                                    npu_state_vpop_r <= 1'b0;
                                end
                                default: npu_done_r <= 1'b1;   // SET_ROW, SET_TAB
                            endcase
                        end
                        default: npu_done_r <= 1'b1;
                    endcase
                end

                // ===== LOAD_X：等 loader 讀完 =====
                S_LDWAIT: if (!ld_busy) begin
                    state            <= S_DONE;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end

                // ===== QSTART: registered init decoupled from npu_cmd =====
                S_QSTART: begin
                    rc_b     <= q_cmd_rs1[9];
                    q_rows   <= q_cmd_rs1[8:0];
                    q_groups <= q_cmd_rs2;
                    q_m      <= 9'd0;
                    q_g      <= 3'd0;
                    rc_m     <= 9'd0;
                    vf_wr    <= 6'd0;  vf_rd <= 6'd0;  vf_cnt <= 7'd0;  vf_ne_r <= 1'b0;
                    for (qi = 0; qi < LANES; qi = qi + 1) q_csum[qi] <= 17'sd0;
                    q_alive <= {LANES{1'b0}};
                    q_active <= (q_cmd_rs1[8:0] != 9'd0) && (q_cmd_rs2 != 3'd0);
                    if (wb_en && (q_cmd_rs1[8:0] != 9'd0) && (q_cmd_rs2 != 3'd0)) begin
                        wb_active    <= 1'b1;
                        wb_plan_vld  <= 1'b0;
                        wb_cur_addr  <= wb_addr;
                        wb_row_base  <= wb_addr;
                        wb_rleft     <= wb_row_words;
                        wb_rows_left <= wb_rows;
                    end
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                // ===== VEC START: registered init decoupled from npu_cmd =====
                S_VSTART: begin
                    v_ha <= 17'd0;  v_ha_rem <= v_Ha;  v_pa <= 18'd0;  v_pa_rem <= {1'b0, v_Pa};
                    v_hb <= 17'd0;  v_hb_rem <= v_Hb;  v_pb <= 17'd0;  v_pb_rem <= v_Pb;
                    v_rlen_ok4_r <= (v_rlen == 17'd0) || (v_rlen[1:0] == 2'd0);
                    v_rlen_ok2_r <= (v_rlen == 17'd0) || !v_rlen[0];
                    va_p1_r      <= (v_Pa == 17'd1);
                    va_h1_r      <= (v_Ha == 17'd1);
                    vb_p1_r      <= (v_Pb == 17'd1);
                    vb_h1_r      <= (v_Hb == 17'd1);
                    run_xa <= 16'd0;
                    v_cnt  <= 2'd0;
                    vf_wr  <= 6'd0;  vf_rd <= 6'd0;  vf_cnt <= 7'd0;  vf_ne_r <= 1'b0;
                    v_active <= !((v_nof || wb_en) && v_n == 17'd0);
                    if (wb_en && !v_nof && (v_n != 17'd0)) begin
                        wb_active    <= 1'b1;
                        wb_plan_vld  <= 1'b0;
                        wb_cur_addr  <= wb_addr;
                        wb_row_base  <= wb_addr;
                        wb_rleft     <= wb_row_words;
                        wb_rows_left <= wb_rows;
                    end
                    v_rleft <= v_rlen;  v_row <= 9'd0;  v_racc <= 32'sd0;
                    v_ecnt <= 17'd0;  v_rem <= v_n;  v_kw <= 14'd0;  v_lr <= 8'd0;
                    v_rem_ge4_r <= |v_n[16:2];
                    v_rem_ge2_r <= |v_n[16:1];
                    v_rem_eq4_r <= (v_n == 17'd4);
                    v_rem_eq2_r <= (v_n == 17'd2);
                    v_rem_eq1_r <= (v_n == 17'd1);
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                // ===== SMX START_A/B: registered init decoupled from npu_cmd =====
                S_SMSTART_A: begin
                    sm_ba      <= 17'd0;  sm_rs <= 17'd0;  sm_rs_next <= {7'd0, sm_rstep};
                    sm_c       <= 9'd0;   sm_c_rem <= sm_L;  sm_r <= 11'd0;
                    sa_rem_ge2_r  <= |sm_L[8:1];
                    sa_rem_ge4_r  <= |sm_L[8:2];
                    sa_rem_hi_z_r <= !(|sm_L[8:3]);
                    sb_rem_hi_z_r <= !(|sm_L[8:2]);
                    sm_ph       <= 1'b0;
                    sa_max_wait <= 1'b0;
                    sm_done     <= 11'd0;
                    run_xa     <= 16'd0;
                    sa_active  <= (sm_L != 9'd0) && (sm_rows != 11'd0);
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                S_SMSTART_B: begin
                    sm_ba     <= 17'd0;  sm_rs <= 17'd0;  sm_rs_next <= {7'd0, sm_rstep};
                    sm_c      <= 9'd0;   sm_c_rem <= sm_L;  sm_r <= 11'd0;
                    sa_rem_ge2_r  <= |sm_L[8:1];
                    sa_rem_ge4_r  <= |sm_L[8:2];
                    sa_rem_hi_z_r <= !(|sm_L[8:3]);
                    sb_rem_hi_z_r <= !(|sm_L[8:2]);
                    sm_ob     <= 2'd0;
                    run_xa    <= 16'd0;
                    vf_wr     <= 6'd0;  vf_rd <= 6'd0;  vf_cnt <= 7'd0;  vf_ne_r <= 1'b0;
                    sb_active <= (sm_L != 9'd0) && (sm_rows != 11'd0);
                    if (wb_en && (sm_L != 9'd0) && (sm_rows != 11'd0)) begin
                        wb_active    <= 1'b1;
                        wb_plan_vld  <= 1'b0;
                        wb_cur_addr  <= wb_addr;
                        wb_row_base  <= wb_addr;
                        wb_rleft     <= wb_row_words;
                        wb_rows_left <= wb_rows;
                    end
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                // ===== READ_C: BRAM read -> isolate flop -> 4x6 pre-mux -> final 4-to-1 select =====
                S_RC1: begin
                    state            <= S_RC1A;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end

                S_RC1A: begin
                    state            <= S_RC1B;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end

                S_RC1B: begin
                    rc_grp[0] <= rc_csum ? q_csum_ext[{2'd0, rc_lane[2:0]}] : c_rd_rc_ext[{2'd0, rc_lane[2:0]}];
                    rc_grp[1] <= rc_csum ? q_csum_ext[{2'd1, rc_lane[2:0]}] : c_rd_rc_ext[{2'd1, rc_lane[2:0]}];
                    rc_grp[2] <= rc_csum ? q_csum_ext[{2'd2, rc_lane[2:0]}] : c_rd_rc_ext[{2'd2, rc_lane[2:0]}];
                    rc_grp[3] <= rc_csum ? q_csum_ext[{2'd3, rc_lane[2:0]}] : c_rd_rc_ext[{2'd3, rc_lane[2:0]}];
                    state            <= S_RC2;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end

                S_RC2: begin
                    npu_out_r        <= rc_grp[rc_lane[4:3]];
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                // VEC READ waiting for FIFO: fast_vpop answers combinationally when vf_cnt != 0.
                S_VPOP: begin
                    if (vf_cnt != 7'd0) begin
                        state            <= S_IDLE;
                        npu_state_idle_r <= 1'b1;
                        npu_state_vpop_r <= 1'b0;
                    end
                end

                // ===== VEC STOP：等管線與 AXI WB 都走完 =====
                S_VDRAIN: begin
                    if (!v_active && !q_active && !sb_active && !wb_busy &&
                          !(vv1 | vv2 | vv3 | vv4 | vv5 | vv6 | vv7 | vv8 | vv9 | vv10 | vv11 | vv12 | (|lnv) |
                            qv1 | qv2 | qv3 | qv4 | qv5 | qv6 | qv7 | qv8 | qv9 | qv10 | qv11 |
                            sav1 | sav2 | sav3 | sav4 | sav5 | sam_v | sa_mx_wr1 | sa_mx_wr |
                            sbv1 | sbv2 | sbv3 | sbv4 | sbv5 | sbv6 | sbv7 | sbv8 | sbv9 | sbv10)) begin
                        wb_en            <= 1'b0;
                        state            <= S_DONE;
                        npu_state_idle_r <= 1'b0;
                        npu_state_vpop_r <= 1'b0;
                    end
                end

                // ===== SMX READ_SUM：等第 r 列的 sum 寫好（sum_q 在下一拍就是新的值）=====
                S_SMRD1: if (sm_done > sm_rd_r) begin
                    state            <= S_SMRD2;
                    npu_state_idle_r <= 1'b0;
                    npu_state_vpop_r <= 1'b0;
                end

                S_SMRD2: begin
                    npu_out_r        <= sum_q;
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                S_DONE: begin
                    npu_done_r       <= 1'b1;
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end

                default: begin
                    state            <= S_IDLE;
                    npu_state_idle_r <= 1'b1;
                    npu_state_vpop_r <= 1'b0;
                end
            endcase
        end
    end

endmodule


// ===================== 一組 2 個 DSP48E1：一個 DSP 算兩個 int8 乘法 =====================
// a = xa * 2^16 + xb（兩列同一個 k 打包，25 bit），b = w（同一個 k，int8）
//   a * b = (xa*w) * 2^16 + xb*w
// 第 1 個 DSP 加上常數 BETA，第 2 個 DSP 用 PCIN 串接加上第 1 個：
//   p = (xa0*w0 + xa1*w1) * 2^16 + (xb0*w0 + xb1*w1 + BETA)
// 兩個乘積的和在 [-32512, 32768]，加上 BETA = 32640 之後在 [128, 65408]，
// 所以 p[15:0] = b 列的和 + BETA（不會借位），p[32:16] = a 列的和（17 bit 有號），完全精確。
// 暫存器都對到 DSP48E1 裡面（AREG=1、BREG=2；第 1 個 MREG=0、第 2 個 MREG=1；PREG=1），不用 LUT：
//   in → (A, B1) → B2 → P0 / M1 → P1：輸入後 3 拍出結果
// 沒有 reset（有 reset 的暫存器 Vivado 不會收進 DSP）。
(* use_dsp = "yes" *)
module npu_dsp_pair (
    input                    clk,
    input      signed [24:0] a0,
    input             [7:0]  b0,
    input      signed [24:0] a1,
    input             [7:0]  b1,
    output     signed [47:0] p
);
    localparam signed [47:0] BETA = 48'sd32640;
    reg signed [24:0] a0r, a1r;
    reg signed [17:0] b0r1, b0r2, b1r1, b1r2;
    reg signed [47:0] p0, p1;
    reg signed [42:0] m1;
    always @(posedge clk) begin
        a0r  <= a0;
        a1r  <= a1;
        b0r1 <= {{10{b0[7]}}, b0};
        b0r2 <= b0r1;
        b1r1 <= {{10{b1[7]}}, b1};
        b1r2 <= b1r1;
        p0   <= a0r * b0r2 + BETA;   // DSP 0：MREG=0，C = BETA
        m1   <= a1r * b1r2;          // DSP 1：MREG=1
        p1   <= m1 + p0;             // DSP 1：PCIN
    end
    assign p = p1;
endmodule


// ===================== requant：clamp(MBQM(s, mult, shift) + off, mn, mx) =====================
// Same arithmetic as VEC / READ_Q (gemmlowp double rounding, bit exact with TFLM). LSH = 0: no left shift (s stays W bits, smaller multiply).
// Result 5 cycles after input: 1 left shift -> 2 multiply -> 3 multiply pipe -> 4 RoundingDivideByPOT -> 5 + off, clamp
module npu_rq #(parameter W = 20, parameter LSH = 0) (
    input                    clk,
    input  signed [W-1:0]    s,
    input  signed [31:0]     mult,
    input         [4:0]      left,
    input         [4:0]      right,
    input  signed [31:0]     off,
    input  signed [31:0]     mn,
    input  signed [31:0]     mx,
    output reg signed [7:0]  o
);
    wire [31:0] mask = (32'd1 << right) - 32'd1;
    reg [31:0] mask_r, half_r, half_p1_r;
    reg signed [32:0] mn_m_off_r, mx_m_off_r;
    always @(posedge clk) begin
        mask_r     <= mask;
        half_r     <= mask >> 1;
        half_p1_r  <= (mask >> 1) + 32'd1;
        mn_m_off_r <= $signed({mn[31], mn}) - $signed({off[31], off});
        mx_m_off_r <= $signed({mx[31], mx}) - $signed({off[31], off});
    end
    generate
        if (LSH) begin : g_lsh
            reg signed [31:0] a;
            reg signed [63:0] p, p2;
            reg signed [31:0] r;
            always @(posedge clk) begin
                a  <= s <<< left;
                p  <= a * mult;
                p2 <= p;
                begin : rdbp
                    reg signed [63:0] t;
                    reg signed [31:0] h;
                    t = p2 + 64'sd1073741824;
                    h = t[62:31];
                    r <= (h >>> right) + ((h[31] ? ((h & mask_r) > half_p1_r) : ((h & mask_r) > half_r)) ? 32'sd1 : 32'sd0);
                end
                begin : clampo
                    reg [7:0] v_lo;
                    v_lo = r[7:0] + off[7:0];
                    o <= ($signed({r[31], r}) < mn_m_off_r) ? mn[7:0] :
                         ($signed({r[31], r}) > mx_m_off_r) ? mx[7:0] : v_lo;
                end
            end
        end else begin : g_nolsh
            // Drop redundant input delay when LSH==0 and register h between p2+2^30 and RDBP (still 5 cycles).
            reg signed [W+31:0] p, p2;
            reg signed [31:0]   h_r, r;
            always @(posedge clk) begin
                p  <= s * mult;
                p2 <= p;
                begin : hpipe
                    reg signed [63:0] t;
                    t   = p2 + 64'sd1073741824;
                    h_r <= t[62:31];
                end
                r <= (h_r >>> right) + ((h_r[31] ? ((h_r & mask_r) > half_p1_r) : ((h_r & mask_r) > half_r)) ? 32'sd1 : 32'sd0);
                begin : clampo
                    reg [7:0] v_lo;
                    v_lo = r[7:0] + off[7:0];
                    o <= ($signed({r[31], r}) < mn_m_off_r) ? mn[7:0] :
                         ($signed({r[31], r}) > mx_m_off_r) ? mx[7:0] : v_lo;
                end
            end
        end
    endgenerate
endmodule


// ===================== 4-stage pipelined 32x32 multiply high (qph = (a*b + 2^30) >>> 31) =====================
// Four independent single-DSP48E1 partial products (zero cascade across DSPs) -> >200 MHz on Artix-7.
// Latency: 4 cycles (in -> a_r/b_r -> m00..m11 -> s0/s1 -> qph). No reset for DSP packing.
module npu_mul32_qph (
    input                    clk,
    input  signed [31:0]     a,
    input  signed [31:0]     b,
    input         [4:0]      sh,    // right shift of the rounding divide that follows (two cycles after a, b)
    output reg signed [31:0] qph,
    output reg signed [31:0] qpc,   // qph >>> {sh[4:2], 2'b00}
    output reg               qpg,   // the highest bit that shift dropped
    output reg               qps    // OR of the bits below it
);
    (* keep = "true" *) reg [2:0]  shc;
    (* keep = "true" *) reg [26:0] low_mask;
    reg signed [31:0] a_r, b_r;
    wire signed [17:0] a_lo = {1'b0, a_r[16:0]};
    wire signed [14:0] a_hi = a_r[31:17];
    wire signed [17:0] b_lo = {1'b0, b_r[16:0]};
    wire signed [14:0] b_hi = b_r[31:17];
    (* use_dsp = "yes" *) reg signed [35:0] m00;
    (* use_dsp = "yes" *) reg signed [32:0] m01;
    (* use_dsp = "yes" *) reg signed [32:0] m10;
    (* use_dsp = "yes" *) reg signed [29:0] m11;
    (* use_dsp = "no"  *) reg signed [34:0] s0;
    (* use_dsp = "no"  *) reg signed [46:0] s1;
    wire signed [47:0] sum = $signed({{13{s0[34]}}, s0}) + $signed({s1[46], s1});
    always @(posedge clk) begin
        a_r <= a;
        b_r <= b;
        m00 <= a_lo * b_lo;
        m01 <= a_lo * b_hi;
        m10 <= a_hi * b_lo;
        m11 <= a_hi * b_hi;
        s0  <= $signed({18'd0, m00[33:17]}) + $signed({{2{m01[32]}}, m01}) + 35'sd8192;
        s1  <= $signed({{14{m10[32]}}, m10}) + $signed({m11, 17'd0});
        qph <= sum[45:14];
        // The coarse half of the rounding shift fits after this addition; the fine
        // half (0..3) and the rounding are done in the next stage (rdbp_fine).
        shc      <= sh[4:2];
        low_mask <= (sh[4:2] == 3'd0) ? 27'd0 : ((27'd1 << ({sh[4:2], 2'b00} - 5'd1)) - 27'd1);
        qpc <= $signed(sum[45:14]) >>> {shc, 2'b00};
        qpg <= (shc != 3'd0) && sum[14 + {shc, 2'b00} - 1];
        qps <= |(sum[40:14] & low_mask);
    end
endmodule
