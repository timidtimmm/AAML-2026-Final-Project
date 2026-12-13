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
//   funct3 = 1  LOAD_X：rs1 = X 位址（4 byte 對齊），rs2 = word 數         → X_mem[0 .. rs2-1]
//   funct3 = 2  LOAD_W：rs1 = W 位址（4 byte 對齊），rs2[15:0] = Kw（每列幾個 word），
//                       rs2[20:16] = lane 數（1..16）                       → 第 i 個 word 放 lane i/Kw、第 i%Kw 格
//   funct3 = 3  RUN   ：rs1[8:0] = M（列數），rs1[16] = 多算一列「全 1」（得到每條 lane 的 ΣW），rs2 = Kw
//                       rs1[17] = 1：W 全部當成 1 → C[lane][m] = Σ_k X[m][k]（X 每列的總和）
//                       → C[lane][m]，m = 0..M-1；若 rs1[16] = 1，C[lane][M] = Σ_k W[lane][k]
//   funct3 = 4  READ_C：rs1 = m，rs2 = lane → 回傳 C[lane][m]
//   funct3 = 5  QSTART：rs1 = 列數 M，rs2 = 每列幾組 G（1..4）→ 開始依序（m = 0..M-1、g = 0..G-1）算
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
//                       rs1[15:12] = 5 → VEC 參數 rs1[2:0]：0 種類（0 加、1 減、2 乘、3 差的平方）、1 Ha、2 Pa、3 Hb、4 Pb
//   funct3 = 7  VEC   ：rs1[1:0] = 0 → START：從第 0 個元素開始，引擎每拍算一個元素，結果放進 16 個 word 的 FIFO
//                       rs1[1:0] = 1 → READ ：從 FIFO 拿下 4 個結果（4 個 int8，第一個在 [7:0]）
//                       rs1[1:0] = 2 → STOP ：停下引擎、等管線清空（之後才能用其他指令）
//                       第 e 個元素：a = A[(e / Ha) % Pa]、b = B[(e / Hb) % Pb]（A 在 X_mem、B 在 B_mem，int8）
//                       ta = vt1[a]、tb = vt2[b]；s = ta+tb / ta-tb / ta*tb / (ta-tb)^2
//                       out = clamp(MBQM(s, mult, shift) + out_off, act_min, act_max)（和 READ_Q 同一套參數）
//   LOAD_X 的 rs2[31] = 1：讀進 B_mem（VEC 的 b，最多 16384 word）
//   其他 funct3：直接回 done
//
// 容量：X_mem 32768 word（M*Kw ≤ 32768；VEC 的 A ≤ 128 KiB），W_mem 每條 lane 512 word（Kw ≤ 512，K ≤ 2048），
//       C 每條 lane 512 格（M+1 ≤ 512）

module NPU (
    input clk,
    input rst_n,

    // CPU Interface //
    input      [31:0] rs1_i,
    input      [31:0] rs2_i,
    output reg [31:0] NPU_out,
    input             NPU_start,
    output reg        NPU_done,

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
    // ---- AXI 固定值：NPU 只讀不寫，AW / W 永遠不發 ----
    assign M_AXI_AWLEN   = 8'h00;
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

    localparam LANES = 16;

    localparam F3_LOAD_X = 3'd1;
    localparam F3_LOAD_W = 3'd2;
    localparam F3_RUN    = 3'd3;
    localparam F3_READ_C = 3'd4;
    localparam F3_READ_Q = 3'd5;
    localparam F3_SET    = 3'd6;
    localparam F3_VEC    = 3'd7;

    localparam S_IDLE   = 4'd0;
    localparam S_PREP   = 4'd1;   // 算這次 burst 讀幾個
    localparam S_AR     = 4'd2;
    localparam S_R      = 4'd3;
    localparam S_RNEXT  = 4'd4;   // 還要再讀一段嗎？
    localparam S_RUN    = 4'd5;   // 每拍送一組 X/W 位址進管線
    localparam S_DRAIN  = 4'd6;   // 等管線最後一組寫進 C
    localparam S_RC1    = 4'd7;   // READ_C：C_mem 讀出中
    localparam S_RC2    = 4'd8;   // READ_C：選 lane
    localparam S_DONE   = 4'd9;
    localparam S_Q1     = 4'd10;  // READ_Q：C_mem / row 讀出中
    localparam S_Q2     = 4'd11;  // v = C + chan + row，左移
    localparam S_Q3     = 4'd12;  // 32x32 乘法
    localparam S_Q4     = 4'd13;  // 乘法管線
    localparam S_Q5     = 4'd14;  // 取高位、RoundingDivideByPOT
    localparam S_Q6     = 4'd15;  // + out_off、clamp、打包
    localparam S_VPOP   = 5'd16;  // VEC READ：等 FIFO 有東西
    localparam S_VDRAIN = 5'd17;  // VEC STOP：等管線清空

    reg [4:0]  state;

    // ===================== ① AXI burst 讀（LOAD_X / LOAD_W 共用）=====================
    reg        to_X;          // 讀進來的放 X_mem（1）還是 W_mem（0）
    reg        to_B;          // LOAD_X 的目的地改成 B_mem（VEC 的 b）
    reg [16:0] rd_left;       // 還要讀幾個 word（最多 65536）
    reg [8:0]  burst_beats;   // 這次 burst 讀幾個（1～256）

    // 到下一個 1KB 邊界還剩幾個 word（1～256）→ burst 不會跨 4KB
    wire [8:0] beats_to_1k = 9'd256 - M_AXI_ARADDR[9:2];
    wire [8:0] plan_beats  = (rd_left < beats_to_1k) ? rd_left[8:0] : beats_to_1k;

    assign M_AXI_ARLEN  = burst_beats - 1'b1;
    assign M_AXI_RREADY = (state == S_R);

    // X 寫入位置
    reg [15:0] x_widx;
    // W 寫入位置：第幾條 lane、第幾格
    reg [3:0]  w_lane;
    reg [8:0]  w_row;
    reg [9:0]  Kw_r;          // 每列幾個 word（1..512）

    // ===================== ② 計算（RUN）=====================
    reg [8:0]  M_r;           // 要算幾列（含全 1 那列）
    reg        ones_r;        // 最後一列是全 1
    reg        onesw_r;       // W 當成全 1（算 X 每列的總和）
    reg [8:0]  run_m;         // 目前送的是第幾列
    reg [8:0]  run_q;         // 這列的第幾個 word
    reg [15:0] run_xa;        // X_mem 位址（= m*Kw + q，照順序 +1）

    // 管線的「標籤」：跟著資料往下走，告訴後面這拍的資料是什麼
    //   v：有效   f：這列第一個 word（acc 從 0 開始）   l：這列最後一個 word（要寫 C）
    //   one：這列是全 1 列     m：第幾列
    reg        v1, v2, v3, v4;
    reg        f1, f2, f3, f4;
    reg        l1, l2, l3, l4;
    reg        o1, o2;
    reg [8:0]  m1, m2, m3, m4;
    reg [2:0]  drain_cnt;

    // ===================== ③ READ_C / READ_Q =====================
    reg [8:0]  rc_m;
    reg [3:0]  rc_lane;

    // ---- requant 參數（SET 設定）----
    reg signed [31:0] chan [0:LANES-1];   // 每條 lane 的常數：bias + x_off*ΣW + K*w_off*x_off
    reg signed [31:0] q_mult;
    reg        [4:0]  q_left, q_right;    // shift > 0 → 左移；否則右移 -shift
    reg signed [31:0] q_off, q_min, q_max;
    reg               row_en;
    reg        [31:0] row_mem [0:511];    // 每列的常數：w_off*ΣX[m]
    reg signed [31:0] row_q;
    wire row_we = (state == S_IDLE) && NPU_start && (funct3_i[2:0] == F3_SET) &&
                  (rs1_i[15:12] == 4'd1);
    always @(posedge clk) begin
        if (row_we) row_mem[rs1_i[8:0]] <= rs2_i;
        row_q <= row_mem[rc_m];
    end

    // QSTART 的串流引擎：依序 (m, g) 每拍送一組，管線 5 級後推進 FIFO
    reg               q_active;
    reg [8:0]         q_rows, q_m;
    reg [2:0]         q_groups, q_g;
    reg               qv1, qv2, qv3, qv4, qv5;
    reg [1:0]         qg1;
    reg signed [31:0] qa [0:3];   // v << left
    reg signed [63:0] qp [0:3];   // qa * mult
    reg signed [63:0] qp2 [0:3];
    reg signed [31:0] qr [0:3];   // RoundingDivideByPOT 之後
    wire [31:0] q_mask = (32'd1 << q_right) - 32'd1;

    // ---- 記憶體 ----
    reg [31:0] X_mem [0:32767];   // 32K word（128 KiB）：64K 會用掉 64 塊 BRAM，佈線太擠，CPU timing 過不了
    reg [31:0] xr1, xr2;      // X 讀出（2 拍，讓 Vivado 用 BRAM 的 output register）
    wire [31:0] x_use = o2 ? 32'h01010101 : xr2;

    wire x_we = M_AXI_RVALID && M_AXI_RREADY && to_X && !to_B;
    wire b_we = M_AXI_RVALID && M_AXI_RREADY && to_X && to_B;
    wire w_we = M_AXI_RVALID && M_AXI_RREADY && !to_X;

    // ===================== ④ VEC：逐元素運算 =====================
    reg [1:0]  v_kind;                  // 0 加、1 減、2 乘、3 差的平方
    reg [16:0] v_Ha, v_Pa, v_Hb, v_Pb;  // 第 e 個元素：a 用 (e/Ha)%Pa、b 用 (e/Hb)%Pb
    reg [16:0] v_ha, v_hb, v_pb;        // 位址產生器：hold 計數、目前索引
    reg [17:0] v_pa;                    // 18 位元：X_mem 的位址要用完整的 [17:2]（不能有固定 0 的位元，
                                        //   否則串接的 BRAM 的 ADDR15 會接到常數，Vivado DRC REQP-1962）
    reg        v_active;                // 引擎在跑（START 之後、STOP 之前）
    reg [1:0]  v_cnt;                   // 下一個送出的元素在 word 裡的第幾個 byte
    reg [31:0] vfifo [0:15];            // 算好的結果（每格 4 個 int8）
    reg [3:0]  vf_wr, vf_rd;
    reg [4:0]  vf_cnt;
    // 還能送新元素嗎：FIFO 用了不到 12 格（管線裡最多再 3 個 word 在路上）
    wire       v_go   = v_active && (vf_cnt < 5'd12);
    // QSTART：從送出到推進 FIFO 要 6 拍 → 最多 6 個 word 在路上，FIFO 少於 10 格才送（9 + 6 ≤ 16）
    // （VEC：最多 10 個元素在管線 + 3 個在組 word → 4 個 word，11 + 4 ≤ 16）
    wire       q_go   = q_active && (vf_cnt < 5'd10);

    reg signed [31:0] vt1 [0:255];      // a 表（CPU 用參考公式算好）
    reg signed [31:0] vt2 [0:255];      // b 表
    reg [31:0] B_mem [0:16383];
    reg [31:0] br1, br2;

    // 管線標籤：1 送出 → 2 資料到 → 3 查表 → 4 組合 → 5 s → 6 左移 → 7 乘 → 8 管線 → 9 RDBP → 10 clamp
    reg        vv1, vv2, vv3, vv4, vv5, vv6, vv7, vv8, vv9;
    reg [1:0]  vj1, vj2, vj3, vj4, vj5, vj6, vj7, vj8, vj9;
    reg [1:0]  vsa1, vsa2, vsb1, vsb2;  // word 裡的第幾個 byte
    reg signed [31:0] vta, vtb, vd, vpm, vs, va2, vr;
    reg signed [63:0] vp, vp2;
    reg [31:0] vres;

    // X_mem 的讀取位址一律是暫存器 run_xa（RUN 和 VEC 共用）。
    // 不能用 mux 的輸出：串接的 BRAM 會各自複製一份 mux，ADDR15 就不是同一條線（DRC REQP-1962）。
    // VEC 模式下 run_xa 提前一拍放好「這拍要送出的元素」的 word 位址。
    wire        va_wrap = (v_ha + 1'b1 == v_Ha);
    wire [17:0] va_next = !va_wrap ? v_pa : ((v_pa + 1'b1 == {1'b0, v_Pa}) ? 18'd0 : v_pa + 1'b1);

    always @(posedge clk) begin
        if (x_we) X_mem[x_widx[14:0]] <= M_AXI_RDATA;
        xr1 <= X_mem[run_xa[14:0]];
        xr2 <= xr1;
        if (b_we) B_mem[x_widx[13:0]] <= M_AXI_RDATA;
        br1 <= B_mem[v_pb[15:2]];
        br2 <= br1;
    end

    // 管線最後一級：+ out_off、clamp；第 4 個 byte 到齊就推進 FIFO
    wire signed [31:0] v_o_raw = vr + q_off;
    wire signed [31:0] v_o = (v_o_raw < q_min) ? q_min : ((v_o_raw > q_max) ? q_max : v_o_raw);
    wire       q_push = qv5;
    wire       v_push = (vv9 && (vj9 == 2'd3)) || q_push;
    wire       v_pop  = (state == S_VPOP) && (vf_cnt != 5'd0);
    // QSTART 最後一級：+ out_off、clamp、打包 4 個
    reg [31:0] q_word;
    integer qk;
    always @(*) begin
        q_word = 32'd0;
        for (qk = 0; qk < 4; qk = qk + 1) begin : qclamp
            reg signed [31:0] o;
            o = qr[qk] + q_off;
            if (o < q_min) o = q_min;
            if (o > q_max) o = q_max;
            q_word[qk*8 +: 8] = o[7:0];
        end
    end
    always @(posedge clk) if (v_push) vfifo[vf_wr] <= q_push ? q_word : {v_o[7:0], vres[23:0]};

    wire signed [7:0] v_a = xr2[{vsa2, 3'b000} +: 8];
    wire signed [7:0] v_b = br2[{vsb2, 3'b000} +: 8];

    // 表格寫入（SET 3、4）
    wire vt_we = (state == S_IDLE) && NPU_start && (funct3_i[2:0] == F3_SET);
    always @(posedge clk) begin
        if (vt_we && rs1_i[15:12] == 4'd3) vt1[rs1_i[7:0]] <= rs2_i;
        if (vt_we && rs1_i[15:12] == 4'd4) vt2[rs1_i[7:0]] <= rs2_i;
    end

    // 資料管線（和 RUN 一樣：標籤跟著資料走）
    always @(posedge clk) begin
        // 3：查表
        vta <= vt1[v_a + 8'd128];
        vtb <= vt2[v_b + 8'd128];
        // 4：組合
        vd  <= (v_kind == 2'd0) ? vta + vtb : vta - vtb;
        vpm <= vta * vtb;
        // 5：s
        vs  <= (v_kind == 2'd2) ? vpm : (v_kind == 2'd3) ? vd * vd : vd;
        // 6～9：MBQM（和 READ_Q 相同的公式）
        va2 <= vs <<< q_left;
        vp  <= va2 * q_mult;
        vp2 <= vp;
        begin : vrdbp
            reg signed [63:0] t;
            reg signed [31:0] h;
            t = vp2 + 64'sd1073741824;
            h = t[62:31];
            vr <= (h >>> q_right) +
                  (((h & q_mask) > ((q_mask >> 1) + {31'd0, h[31]})) ? 32'sd1 : 32'sd0);
        end
    end

    // 每條 lane 自己的 W_mem、乘法、累加、C_mem
    wire [31:0] c_rd [0:LANES-1];

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : lane
            reg [31:0] W_mem [0:511];
            reg [31:0] wr1, wr2;
            wire [31:0] w_use = onesw_r ? 32'h01010101 : wr2;
            reg signed [15:0] p0, p1, p2, p3;
            reg signed [31:0] acc;
            reg [31:0] C_mem [0:511];
            reg [31:0] c_q;

            always @(posedge clk) begin
                if (w_we && w_lane == g) W_mem[w_row] <= M_AXI_RDATA;
                wr1 <= W_mem[run_q];
                wr2 <= wr1;

                // 第 3 拍：4 個乘法（byte 0 是 k 最小的那個，little endian）
                p0 <= $signed(x_use[ 7: 0]) * $signed(w_use[ 7: 0]);
                p1 <= $signed(x_use[15: 8]) * $signed(w_use[15: 8]);
                p2 <= $signed(x_use[23:16]) * $signed(w_use[23:16]);
                p3 <= $signed(x_use[31:24]) * $signed(w_use[31:24]);

                // 第 4 拍：加起來、累加
                if (v3) acc <= (f3 ? 32'sd0 : acc) + p0 + p1 + p2 + p3;

                // 第 5 拍：這列做完 → 寫 C
                if (v4 && l4) C_mem[m4] <= acc;

                // READ_C
                c_q <= C_mem[rc_m];
            end
            assign c_rd[g] = c_q;
        end
    endgenerate

    // ===================== 控制 =====================
    integer qi;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= S_IDLE;  NPU_done <= 1'b0;  NPU_out <= 32'd0;
            M_AXI_ARADDR <= 32'd0;  M_AXI_ARVALID <= 1'b0;
            M_AXI_AWADDR <= 32'd0;  M_AXI_AWVALID <= 1'b0;
            M_AXI_WDATA  <= 32'd0;  M_AXI_WVALID  <= 1'b0;  M_AXI_WLAST <= 1'b0;
            to_X <= 1'b0;  to_B <= 1'b0;  rd_left <= 17'd0;  burst_beats <= 9'd0;
            v_kind <= 2'd0;  v_Ha <= 17'd1;  v_Pa <= 17'd1;  v_Hb <= 17'd1;  v_Pb <= 17'd1;
            v_ha <= 17'd0;  v_pa <= 18'd0;  v_hb <= 17'd0;  v_pb <= 17'd0;
            v_active <= 1'b0;  v_cnt <= 2'd0;  vf_wr <= 4'd0;  vf_rd <= 4'd0;  vf_cnt <= 5'd0;
            vv1 <= 1'b0; vv2 <= 1'b0; vv3 <= 1'b0; vv4 <= 1'b0; vv5 <= 1'b0;
            vv6 <= 1'b0; vv7 <= 1'b0; vv8 <= 1'b0; vv9 <= 1'b0;
            vj1 <= 2'd0; vj2 <= 2'd0; vj3 <= 2'd0; vj4 <= 2'd0; vj5 <= 2'd0;
            vj6 <= 2'd0; vj7 <= 2'd0; vj8 <= 2'd0; vj9 <= 2'd0;
            vsa1 <= 2'd0; vsa2 <= 2'd0; vsb1 <= 2'd0; vsb2 <= 2'd0;
            vres <= 32'd0;
            x_widx <= 16'd0;  w_lane <= 4'd0;  w_row <= 9'd0;  Kw_r <= 10'd1;
            M_r <= 9'd0;  ones_r <= 1'b0;  onesw_r <= 1'b0;  run_m <= 9'd0;  run_q <= 9'd0;  run_xa <= 16'd0;
            v1 <= 1'b0; v2 <= 1'b0; v3 <= 1'b0; v4 <= 1'b0;
            f1 <= 1'b0; f2 <= 1'b0; f3 <= 1'b0; f4 <= 1'b0;
            l1 <= 1'b0; l2 <= 1'b0; l3 <= 1'b0; l4 <= 1'b0;
            o1 <= 1'b0; o2 <= 1'b0;
            m1 <= 9'd0; m2 <= 9'd0; m3 <= 9'd0; m4 <= 9'd0;
            drain_cnt <= 3'd0;
            rc_m <= 9'd0;  rc_lane <= 4'd0;
            q_active <= 1'b0;  q_rows <= 9'd0;  q_m <= 9'd0;  q_groups <= 3'd0;  q_g <= 3'd0;
            qv1 <= 1'b0;  qv2 <= 1'b0;  qv3 <= 1'b0;  qv4 <= 1'b0;  qv5 <= 1'b0;  qg1 <= 2'd0;
            q_mult <= 32'sd0;  q_left <= 5'd0;  q_right <= 5'd0;
            q_off <= 32'sd0;  q_min <= -32'sd128;  q_max <= 32'sd127;  row_en <= 1'b0;
            for (qi = 0; qi < LANES; qi = qi + 1) chan[qi] <= 32'sd0;
            for (qi = 0; qi < 4; qi = qi + 1) begin
                qa[qi] <= 32'sd0;  qp[qi] <= 64'sd0;  qp2[qi] <= 64'sd0;  qr[qi] <= 32'sd0;
            end
        end else begin
            NPU_done <= 1'b0;

            // ---- 管線標籤：每拍往下推一格（S_RUN 才會送有效的）----
            v1 <= (state == S_RUN);
            f1 <= (run_q == 9'd0);
            l1 <= (run_q == Kw_r - 1'b1);
            o1 <= ones_r && (run_m == M_r - 1'b1);
            m1 <= run_m;
            v2 <= v1;  f2 <= f1;  l2 <= l1;  o2 <= o1;  m2 <= m1;
            v3 <= v2;  f3 <= f2;  l3 <= l2;              m3 <= m2;
            v4 <= v3;  f4 <= f3;  l4 <= l3;              m4 <= m3;

            // VEC 管線標籤
            vv1  <= v_go;  vj1 <= v_cnt;  vsa1 <= v_pa[1:0];  vsb1 <= v_pb[1:0];
            vv2  <= vv1;  vj2 <= vj1;  vsa2 <= vsa1;  vsb2 <= vsb1;
            vv3  <= vv2;  vj3 <= vj2;
            vv4  <= vv3;  vj4 <= vj3;
            vv5  <= vv4;  vj5 <= vj4;
            vv6  <= vv5;  vj6 <= vj5;
            vv7  <= vv6;  vj7 <= vj6;
            vv8  <= vv7;  vj8 <= vj7;
            vv9  <= vv8;  vj9 <= vj8;

            // ===== VEC 引擎：每拍送出一個元素（FIFO 快滿就停），位址產生器往前走 =====
            if (v_go) begin
                v_ha   <= va_wrap ? 17'd0 : v_ha + 1'b1;
                v_pa   <= va_next;
                run_xa <= va_next[17:2];   // 下一拍要送出的元素
                if (v_hb + 1'b1 == v_Hb) begin
                    v_hb <= 17'd0;
                    v_pb <= (v_pb + 1'b1 == v_Pb) ? 17'd0 : v_pb + 1'b1;
                end else v_hb <= v_hb + 1'b1;
                v_cnt <= v_cnt + 1'b1;
            end
            if (vv9) vres[vj9*8 +: 8] <= v_o[7:0];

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
            qv1 <= q_go;  qg1 <= q_g[1:0];
            qv2 <= qv1;  qv3 <= qv2;  qv4 <= qv3;  qv5 <= qv4;
            // 2：v = C + chan + row，左移（c_q、row_q 在 qv1 這拍有效）
            for (qi = 0; qi < 4; qi = qi + 1)
                qa[qi] <= ($signed(c_rd[{qg1, qi[1:0]}]) + chan[{qg1, qi[1:0]}] +
                           (row_en ? row_q : 32'sd0)) <<< q_left;
            // 3、4：乘法（兩級，讓 Vivado 用 DSP 的管線暫存器）
            for (qi = 0; qi < 4; qi = qi + 1) qp[qi]  <= qa[qi] * q_mult;
            for (qi = 0; qi < 4; qi = qi + 1) qp2[qi] <= qp[qi];
            // 5：SaturatingRoundingDoublingHighMul = (a*m + 2^30) >> 31；RoundingDivideByPOT
            for (qi = 0; qi < 4; qi = qi + 1) begin : rdbp
                reg signed [63:0] t;
                reg signed [31:0] h;
                t = qp2[qi] + 64'sd1073741824;
                h = t[62:31];
                qr[qi] <= (h >>> q_right) +
                          (((h & q_mask) > ((q_mask >> 1) + {31'd0, h[31]})) ? 32'sd1 : 32'sd0);
            end
            if (v_push) vf_wr <= vf_wr + 1'b1;
            if (v_pop)  vf_rd <= vf_rd + 1'b1;
            vf_cnt <= vf_cnt + (v_push ? 5'd1 : 5'd0) - (v_pop ? 5'd1 : 5'd0);

            case (state)
                S_IDLE: if (NPU_start) begin
                    case (funct3_i[2:0])
                        F3_LOAD_X: begin
                            M_AXI_ARADDR <= rs1_i;
                            rd_left      <= rs2_i[16:0];
                            to_X         <= 1'b1;
                            to_B         <= rs2_i[31];
                            x_widx       <= 16'd0;
                            state        <= (rs2_i[16:0] == 17'd0) ? S_DONE : S_PREP;
                        end
                        F3_LOAD_W: begin
                            M_AXI_ARADDR <= rs1_i;
                            Kw_r         <= rs2_i[9:0];
                            rd_left      <= rs2_i[9:0] * rs2_i[20:16];   // Kw × lane 數
                            to_X         <= 1'b0;
                            w_lane       <= 4'd0;
                            w_row        <= 9'd0;
                            state        <= (rs2_i[9:0] == 10'd0 || rs2_i[20:16] == 5'd0) ? S_DONE : S_PREP;
                        end
                        F3_RUN: begin
                            M_r          <= rs1_i[8:0] + rs1_i[16];      // 全 1 列也算一列
                            ones_r       <= rs1_i[16];
                            onesw_r      <= rs1_i[17];
                            Kw_r         <= rs2_i[9:0];
                            run_m        <= 9'd0;
                            run_q        <= 9'd0;
                            run_xa       <= 16'd0;
                            state        <= (rs2_i[9:0] == 10'd0 || (rs1_i[8:0] + rs1_i[16]) == 9'd0) ? S_DONE : S_RUN;
                        end
                        F3_READ_C: begin
                            rc_m         <= rs1_i[8:0];
                            rc_lane      <= rs2_i[3:0];
                            state        <= S_RC1;
                        end
                        F3_READ_Q: begin   // QSTART
                            q_rows   <= rs1_i[8:0];
                            q_groups <= rs2_i[2:0];
                            q_m      <= 9'd0;
                            q_g      <= 3'd0;
                            rc_m     <= 9'd0;
                            vf_wr    <= 4'd0;  vf_rd <= 4'd0;  vf_cnt <= 5'd0;
                            q_active <= (rs1_i[8:0] != 9'd0) && (rs2_i[2:0] != 3'd0);
                            state    <= S_DONE;
                        end
                        F3_SET: begin
                            if (rs1_i[15:12] == 4'd0) chan[rs1_i[3:0]] <= rs2_i;
                            if (rs1_i[15:12] == 4'd2) begin
                                case (rs1_i[2:0])
                                    3'd0: q_mult <= rs2_i;
                                    3'd1: begin   // shift：正的左移，負的右移
                                        q_left  <= rs2_i[31] ? 5'd0 : rs2_i[4:0];
                                        q_right <= rs2_i[31] ? (5'd0 - rs2_i[4:0]) : 5'd0;
                                    end
                                    3'd2: q_off  <= rs2_i;
                                    3'd3: q_min  <= rs2_i;
                                    3'd4: q_max  <= rs2_i;
                                    default: row_en <= rs2_i[0];
                                endcase
                            end
                            if (rs1_i[15:12] == 4'd5) begin
                                case (rs1_i[2:0])
                                    3'd0: v_kind <= rs2_i[1:0];
                                    3'd1: v_Ha   <= rs2_i[16:0];
                                    3'd2: v_Pa   <= rs2_i[16:0];
                                    3'd3: v_Hb   <= rs2_i[16:0];
                                    default: v_Pb <= rs2_i[16:0];
                                endcase
                            end
                            state <= S_DONE;   // row、vt1、vt2 的寫入在 row_we / vt_we
                        end
                        F3_VEC: begin
                            case (rs1_i[1:0])
                                2'd0: begin   // START
                                    v_ha <= 17'd0;  v_pa <= 18'd0;  v_hb <= 17'd0;  v_pb <= 17'd0;
                                    run_xa <= 16'd0;   // 第 0 個元素的 word
                                    v_cnt  <= 2'd0;
                                    vf_wr  <= 4'd0;  vf_rd <= 4'd0;  vf_cnt <= 5'd0;
                                    v_active <= 1'b1;
                                    state  <= S_DONE;
                                end
                                2'd1: state <= S_VPOP;   // READ
                                default: begin           // STOP
                                    v_active <= 1'b0;
                                    q_active <= 1'b0;
                                    state    <= S_VDRAIN;
                                end
                            endcase
                        end
                        default: state <= S_DONE;
                    endcase
                end

                // ===== AXI burst 讀：每段最多 256 個 word，切在 1KB 邊界 =====
                S_PREP: begin
                    burst_beats   <= plan_beats;
                    M_AXI_ARVALID <= 1'b1;
                    state         <= S_AR;
                end

                S_AR: begin
                    if (M_AXI_ARVALID && M_AXI_ARREADY) begin
                        M_AXI_ARVALID <= 1'b0;
                        state         <= S_R;
                    end
                end

                S_R: begin
                    if (M_AXI_RVALID && M_AXI_RREADY) begin
                        if (to_X) begin
                            x_widx <= x_widx + 1'b1;
                        end else if (w_row == Kw_r - 1'b1) begin   // 這條 lane 滿了，換下一條
                            w_row  <= 9'd0;
                            w_lane <= w_lane + 1'b1;
                        end else begin
                            w_row  <= w_row + 1'b1;
                        end
                        if (M_AXI_RLAST) state <= S_RNEXT;
                    end
                end

                S_RNEXT: begin
                    if (rd_left > burst_beats) begin
                        rd_left      <= rd_left - burst_beats;
                        M_AXI_ARADDR <= M_AXI_ARADDR + {burst_beats, 2'b00};
                        state        <= S_PREP;
                    end else begin
                        state <= S_DONE;
                    end
                end

                // ===== 計算：每拍送一組位址（X_mem[run_xa]、W_mem[run_q]）=====
                S_RUN: begin
                    run_xa <= run_xa + 1'b1;
                    if (run_q == Kw_r - 1'b1) begin
                        run_q <= 9'd0;
                        run_m <= run_m + 1'b1;
                        if (run_m == M_r - 1'b1) begin   // 最後一組送出去了
                            drain_cnt <= 3'd0;
                            state     <= S_DRAIN;
                        end
                    end else begin
                        run_q <= run_q + 1'b1;
                    end
                end

                // 最後一組：送出 → 1 拍 v1 → v2 → v3 → v4 寫 C。等 v4 那拍寫完再回 done
                S_DRAIN: begin
                    drain_cnt <= drain_cnt + 1'b1;
                    if (drain_cnt == 3'd5) state <= S_DONE;
                end

                // ===== READ_C：C_mem 讀出要 1 拍，再選 lane =====
                S_RC1: state <= S_RC2;

                S_RC2: begin
                    NPU_out  <= c_rd[rc_lane];
                    NPU_done <= 1'b1;
                    state    <= S_IDLE;
                end

                // ===== VEC READ：FIFO 有東西就拿一格 =====
                S_VPOP: begin
                    if (vf_cnt != 5'd0) begin
                        NPU_out  <= vfifo[vf_rd];
                        NPU_done <= 1'b1;
                        state    <= S_IDLE;
                    end
                end

                // ===== VEC STOP：等管線裡的元素都走完 =====
                S_VDRAIN: begin
                    if (!(vv1 | vv2 | vv3 | vv4 | vv5 | vv6 | vv7 | vv8 | vv9 |
                          qv1 | qv2 | qv3 | qv4 | qv5)) state <= S_DONE;
                end

                S_DONE: begin
                    NPU_done <= 1'b1;
                    state    <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule
