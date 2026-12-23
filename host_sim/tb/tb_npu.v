`timescale 1ns / 1ps
// NPU 隨機測試：AXI slave 記憶體模型（隨機 ARREADY / RVALID 延遲），
// 隨機 M/K/lane 數/位址，跑 LOAD_X → (LOAD_W → RUN → READ_C) 並和 testbench 自己算的答案比對。
module tb_npu;
    reg clk = 0, rst_n = 0;
    always #5 clk = ~clk;

    reg  [31:0] rs1, rs2;
    reg  [3:0]  f3;
    reg         start;
    wire [31:0] npu_out;
    wire        done;

    wire [31:0] araddr;  wire [7:0] arlen;  wire arvalid;  reg arready;
    reg  [31:0] rdata;   reg rlast, rvalid;  wire rready;
    wire awvalid, wvalid;
    wire [31:0] awaddr, wdata;  wire [7:0] awlen;  wire [3:0] wstrb;  wire wlast;
    reg  awready, wready, bvalid;

    NPU dut (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(rs1), .rs2_i(rs2), .NPU_out(npu_out), .NPU_start(start), .NPU_done(done),
        .funct3_i(f3), .funct7_i(32'd0),
        .M_AXI_AWADDR(awaddr), .M_AXI_AWLEN(awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(), .M_AXI_AWLOCK(),
        .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(awvalid), .M_AXI_AWREADY(awready),
        .M_AXI_WDATA(wdata), .M_AXI_WSTRB(wstrb), .M_AXI_WLAST(wlast), .M_AXI_WVALID(wvalid), .M_AXI_WREADY(wready),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(bvalid), .M_AXI_BREADY(),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    // ---- DDR 模型：byte 陣列，2MB ----
    localparam MEMB = 2097152;
    reg [7:0] mem [0:MEMB-1];

    // AXI read slave: accepts up to ar_cap (3, or 8 for the column gather) burst addresses, returns their data in
    // order after a random delay; RVALID also drops at random.
    reg [31:0] cur_addr;  reg [8:0] beats_left;  reg busy;
    reg [31:0] arq_addr [0:9];  reg [8:0] arq_len [0:9];
    integer    arq_n = 0, max_ar = 0, ai, ar_cap = 3;
    integer errors = 0;
    always @(posedge clk) begin
        if (!rst_n) begin
            arready <= 0; rvalid <= 0; rlast <= 0; busy <= 0; arq_n = 0;
        end else begin
            if (arvalid && arready) begin
                if ((araddr[11:0] + (arlen + 1) * 4) > 4096) begin
                    $display("ERROR: burst crosses 4KB: addr=%h len=%d", araddr, arlen); errors = errors + 1;
                end
                if (araddr[1:0] != 0) begin $display("ERROR: unaligned AR %h", araddr); errors = errors + 1; end
                arq_addr[arq_n] = araddr;  arq_len[arq_n] = arlen + 1;  arq_n = arq_n + 1;
                if (arq_n + busy > max_ar) max_ar = arq_n + busy;
            end
            if (busy) begin
                if (rvalid && rready) begin
                    cur_addr   <= cur_addr + 4;
                    beats_left <= beats_left - 1;
                    if (beats_left == 1) begin busy <= 0; rvalid <= 0; rlast <= 0; end
                    else begin
                        rvalid <= ($random % 4) != 0;
                        rdata  <= {mem[cur_addr+7], mem[cur_addr+6], mem[cur_addr+5], mem[cur_addr+4]};
                        rlast  <= (beats_left == 2);
                    end
                end else if (!rvalid && ($random % 4) != 0) begin
                    rvalid <= 1;
                    rdata  <= {mem[cur_addr+3], mem[cur_addr+2], mem[cur_addr+1], mem[cur_addr]};
                    rlast  <= (beats_left == 1);
                end
            end else if (arq_n > 0 && ($random % 3) == 0) begin
                cur_addr <= arq_addr[0];  beats_left <= arq_len[0];  busy <= 1;
                for (ai = 0; ai < 9; ai = ai + 1) begin
                    arq_addr[ai] = arq_addr[ai+1];  arq_len[ai] = arq_len[ai+1];
                end
                arq_n = arq_n - 1;
            end
            arready <= (arq_n < ar_cap) && ($random & 1);
        end
    end

    // AXI write slave：AW 排隊（最多 4 個，NPU 不該超過 2 個在等 B），W 寫進 mem（照 WSTRB），
    // WLAST 之後隨機延遲回 B。wr_ok = 0 時 NPU 不准寫。
    reg        wr_ok = 0;
    reg [31:0] aw_q_addr [0:3];  reg [8:0] aw_q_len [0:3];
    integer    aw_n = 0, w_cnt = 0, b_pend = 0, b_wait = 0, outst = 0, max_outst = 0, n_wbeats = 0;
    reg [31:0] w_addr;
    integer    qi2;
    always @(posedge clk) begin
        if (!rst_n) begin
            awready <= 0; wready <= 0; bvalid <= 0;
        end else begin
            // AW
            if (awvalid && awready) begin
                if (!wr_ok) begin $display("ERROR: NPU wrote while not allowed"); errors = errors + 1; end
                if (awaddr[1:0] != 0) begin $display("ERROR: unaligned AW %h", awaddr); errors = errors + 1; end
                if ((awaddr[11:0] + (awlen + 1) * 4) > 4096) begin $display("ERROR: write burst crosses 4KB"); errors = errors + 1; end
                aw_q_addr[aw_n] = awaddr;  aw_q_len[aw_n] = awlen + 1;  aw_n = aw_n + 1;
                outst = outst + 1;  if (outst > max_outst) max_outst = outst;
                if (outst > 4) begin $display("ERROR: more than 4 writes outstanding"); errors = errors + 1; end
            end
            awready <= (aw_n < 4) && ($random % 3 != 0);
            // W：寫最舊的 AW
            if (wvalid && wready) begin
                if (aw_n == 0) begin $display("ERROR: W before AW"); errors = errors + 1; end
                else begin
                    w_addr = aw_q_addr[0] + w_cnt * 4;
                    if (wstrb[0]) mem[w_addr]     = wdata[7:0];
                    if (wstrb[1]) mem[w_addr + 1] = wdata[15:8];
                    if (wstrb[2]) mem[w_addr + 2] = wdata[23:16];
                    if (wstrb[3]) mem[w_addr + 3] = wdata[31:24];
                    n_wbeats = n_wbeats + 1;
                    w_cnt = w_cnt + 1;
                    if (wlast !== (w_cnt == aw_q_len[0])) begin $display("ERROR: WLAST wrong"); errors = errors + 1; end
                    if (w_cnt == aw_q_len[0]) begin
                        for (qi2 = 0; qi2 < 3; qi2 = qi2 + 1) begin aw_q_addr[qi2] = aw_q_addr[qi2+1]; aw_q_len[qi2] = aw_q_len[qi2+1]; end
                        aw_n = aw_n - 1;  w_cnt = 0;  b_pend = b_pend + 1;
                    end
                end
            end
            wready <= (aw_n > 0) && ($random % 4 != 0);
            // B
            if (bvalid) begin bvalid <= 0; b_pend = b_pend - 1; outst = outst - 1; end
            else if (b_pend > 0) begin
                if (b_wait == 0) begin bvalid <= 1; b_wait = $random & 15; end
                else b_wait = b_wait - 1;
            end
        end
    end

    // ---- 發一個 NPU 指令，等 done ----
    integer cyc;
    task npu_op(input [2:0] fn, input [31:0] a, input [31:0] b, output [31:0] res);
        begin
            @(negedge clk);  f3 = fn;  rs1 = a;  rs2 = b;  start = 1;
            @(negedge clk);  start = 0;
            cyc = 0;
            while (!done) begin @(negedge clk); cyc = cyc + 1;
                if (cyc > 2000000) begin $display("ERROR: timeout fn=%0d", fn); $finish; end
            end
            res = npu_out;
        end
    endtask

    integer t, M, K, Kw, N, lanes, n0, l, m, k, xa, wa, ones;
    // ---- requant reference (gemmlowp form: sign-dependent nudge, truncating divide) ----
    reg signed [31:0] q_mult, q_shift, q_off, q_min, q_max;
    reg signed [31:0] chanv [0:23];
    reg signed [31:0] rowv [0:511];
    reg               q_rowen;
    integer           g, j, sumc [0:23][0:511];
    function automatic signed [7:0] ref_q(input signed [31:0] v);
        reg signed [31:0] a, h, res, o;
        reg signed [63:0] ab, nudge;
        integer left, right;
        reg [31:0] mask, rem, thr;
        begin
            left  = q_shift > 0 ? q_shift : 0;
            right = q_shift > 0 ? 0 : -q_shift;
            a = v * (32'sd1 <<< left);
            ab = a * q_mult;
            nudge = (ab >= 0) ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824);
            h = (ab + nudge) / 64'sd2147483648;
            mask = (32'd1 << right) - 1;
            rem = h & mask;
            thr = (mask >> 1) + (h < 0 ? 1 : 0);
            res = (h >>> right) + ((rem > thr) ? 1 : 0);
            o = res + q_off;
            if (o < q_min) o = q_min;
            if (o > q_max) o = q_max;
            ref_q = o[7:0];
        end
    endfunction
    function automatic signed [7:0] ref_g(input signed [31:0] v, input signed [31:0] mlt, input signed [31:0] sh,
                                          input signed [31:0] of, input signed [31:0] mn, input signed [31:0] mx);
        reg signed [31:0] a, h, res, o;
        reg signed [63:0] ab, nudge;
        integer left, right;
        reg [31:0] mask, rem, thr;
        begin
            left  = sh > 0 ? sh : 0;
            right = sh > 0 ? 0 : -sh;
            a = v * (32'sd1 <<< left);
            ab = a * mlt;
            nudge = (ab >= 0) ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824);
            h = (ab + nudge) / 64'sd2147483648;
            mask = (32'd1 << right) - 1;
            rem = h & mask;
            thr = (mask >> 1) + (h < 0 ? 1 : 0);
            res = (h >>> right) + ((rem > thr) ? 1 : 0);
            o = res + of;
            if (o < mn) o = mn;
            if (o > mx) o = mx;
            ref_g = o[7:0];
        end
    endfunction
    integer s, sum, sumw, pmode;
    // 測試資料：0 隨機；1 全部 -128；2 只用極端值；3 X = 127、W = -128（壓 DSP 打包的範圍）
    function automatic [7:0] pat(input integer mode, input integer isw);
        reg [2:0] r3;
        begin
            r3 = $random;
            case (mode)
                1: pat = 8'h80;
                2: case (r3) 0: pat = 8'h80; 1: pat = 8'h7f; 2: pat = 8'h81; 3: pat = 8'h01;
                             4: pat = 8'hff; 5: pat = 8'h00; 6: pat = 8'h7e; default: pat = 8'h80; endcase
                3: pat = isw ? 8'h80 : 8'h7f;
                default: pat = $random;
            endcase
        end
    endfunction
    reg [31:0] r;
    integer run_cycles;

    initial begin
        start = 0;  f3 = 0;  rs1 = 0;  rs2 = 0;
        repeat (5) @(negedge clk);
        rst_n = 1;

        if (!$test$plusargs("skip_only")) begin
        for (t = 0; t < 40; t = t + 1) begin
            // 隨機尺寸（前幾個固定成邊界情況）
            case (t)
                0: begin M = 1;   Kw = 2;   N = 1;  end
                1: begin M = 3;   Kw = 2;   N = 16; end
                2: begin M = 125; Kw = 16;  N = 20; end
                3: begin M = 2;   Kw = 512; N = 3;  end
                4: begin M = 125; Kw = 32;  N = 125; end
                default: begin M = 1 + ($random & 32'h7f) % 130; Kw = 2 * (1 + ($random & 32'hff) % 32); N = 1 + ($random & 32'h3f); end
            endcase
            K = Kw * 4;
            ones = (t % 3) != 1;
            // 位址：4 byte 對齊，故意不對齊 1KB / 4KB
            xa = (($random & 32'h3ff) * 4) + 4096;
            wa = xa + M * K + (($random & 32'hff) * 4);
            if (wa + N * K >= MEMB) wa = 4096 * 8;
            if (xa + M * K >= wa) xa = 0;    // 太大時從 0 開始
            pmode = (t >= 5) ? (t % 4) : 0;
            for (s = 0; s < M * K; s = s + 1) mem[xa + s] = pat(pmode, 0);
            for (s = 0; s < N * K; s = s + 1) mem[wa + s] = pat(pmode, 1);

            npu_op(1, xa, M * Kw, r);
            for (n0 = 0; n0 < N; n0 = n0 + 24) begin
                lanes = (N - n0 < 24) ? N - n0 : 24;
                npu_op(2, wa + n0 * K, (lanes << 16) | Kw, r);
                npu_op(3, M | (ones << 16), Kw, r);
                npu_op(4, 0, 0, r);  run_cycles = cyc;   // 第一個 READ_C 要等 RUN 做完：量 RUN 的時間
                for (l = 0; l < lanes; l = l + 1) begin
                    for (m = 0; m < M; m = m + 1) begin
                        sum = 0;
                        for (k = 0; k < K; k = k + 1)
                            sum = sum + $signed(mem[xa + m * K + k]) * $signed(mem[wa + (n0 + l) * K + k]);
                        sumc[l][m] = sum;
                        npu_op(4, m, l, r);
                        if ($signed(r) !== sum) begin
                            if (errors < 10) $display("ERROR t=%0d n=%0d m=%0d: got %0d exp %0d", t, n0 + l, m, $signed(r), sum);
                            errors = errors + 1;
                        end
                    end
                    if (ones) begin
                        sumw = 0;
                        for (k = 0; k < K; k = k + 1) sumw = sumw + $signed(mem[wa + (n0 + l) * K + k]);
                        npu_op(4, M, l, r);
                        if ($signed(r) !== sumw) begin
                            if (errors < 10) $display("ERROR t=%0d ones n=%0d: got %0d exp %0d", t, n0 + l, $signed(r), sumw);
                            errors = errors + 1;
                        end
                    end
                end
                // ---- READ_Q：隨機 requant 參數 ----
                q_mult  = 32'sh40000000 + ($random & 32'h3fffffff);
                q_shift = (t % 5 == 0) ? ($random & 3) : -(($random & 32'h7fffffff) % 32);
                q_off   = ($random % 128);
                q_min   = (t % 4 == 0) ? 0 : -128;
                q_max   = 127;
                q_rowen = $random & 1;
                npu_op(6, 32'h2000, q_mult, r);
                npu_op(6, 32'h2001, q_shift, r);
                npu_op(6, 32'h2002, q_off, r);
                npu_op(6, 32'h2003, q_min, r);
                npu_op(6, 32'h2004, q_max, r);
                npu_op(6, 32'h2005, q_rowen, r);
                for (l = 0; l < 24; l = l + 1) begin
                    chanv[l] = $random % (1 << 22);
                    npu_op(6, l, chanv[l], r);
                end
                if (q_rowen) for (m = 0; m < M; m = m + 1) begin
                    rowv[m] = $random % (1 << 20);
                    npu_op(6, 32'h1000 | m, rowv[m], r);
                end
                npu_op(5, M, (lanes + 3) / 4, r);            // QSTART
                for (m = 0; m < M; m = m + 1)
                    for (g = 0; g < 6; g = g + 1)
                        if (4 * g < lanes) begin
                            if (t % 2) repeat ($random & 31) @(negedge clk);   // 有時候讀得很慢，讓 FIFO 塞滿
                            npu_op(7, 1, 0, r);                 // 從 FIFO 拿下一格
                            for (j = 0; j < 4; j = j + 1)
                                if (4 * g + j < lanes &&
                                    $signed(r[j*8 +: 8]) !== ref_q(sumc[4*g+j][m] + chanv[4*g+j] + (q_rowen ? rowv[m] : 0))) begin
                                    if (errors < 10) $display("ERROR READ_Q t=%0d m=%0d lane=%0d got %0d exp %0d", t, m, 4*g+j,
                                        $signed(r[j*8 +: 8]), ref_q(sumc[4*g+j][m] + chanv[4*g+j] + (q_rowen ? rowv[m] : 0)));
                                    errors = errors + 1;
                                end
                        end
                npu_op(7, 2, 0, r);                             // STOP
            end
            // ---- RUN with W = all ones: C[lane][m] = sum_k X[m][k] ----
            npu_op(3, M | (1 << 17), Kw, r);
            for (m = 0; m < M; m = m + 1) begin
                sum = 0;
                for (k = 0; k < K; k = k + 1) sum = sum + $signed(mem[xa + m * K + k]);
                npu_op(4, m, m % 24, r);
                if ($signed(r) !== sum) begin
                    if (errors < 10) $display("ERROR rowsum t=%0d m=%0d got %0d exp %0d", t, m, $signed(r), sum);
                    errors = errors + 1;
                end
            end
            $display("test %0d: M=%0d K=%0d N=%0d ones=%0d pat=%0d run=%0d cycles (ideal %0d)  errors=%0d",
                     t, M, K, N, ones, pmode, run_cycles, (M + ones) * Kw / 2, errors);
        end
        // ================= 非同步 GEMM：W / C 雙緩衝 =================
        // 和新的 npu_gemm.cc 一樣的順序：LOAD_W(t+1) 和 RUN(t+1) 在背景跑，同時讀 tile t 的結果
        begin : async_tests
            integer at, T, tt, bk, nl2, lanes2, achk, nt, use_wb, oa, qlut_on;
            integer qcs_exp [0:23];
            reg signed [7:0] qlut [0:255];
            reg signed [7:0] qv_exp;
            achk = 0;
            for (s = 0; s < 256; s = s + 1) qlut[s] = ((s - 128) ^ 8'h5a);
            for (at = 0; at < 13; at = at + 1) begin
                case (at)
                    0: begin M = 125; Kw = 128; N = 64;  end   // QKV / out-proj 的形狀（縮小 N）
                    1: begin M = 125; Kw = 16;  N = 125; end   // attention：K = 64
                    2: begin M = 63;  Kw = 512; N = 20;  end   // FFN2：K = 2048
                    3: begin M = 1;   Kw = 2;   N = 33;  end
                    12: begin M = 125; Kw = 512; N = 24; end   // full 256KB X_mem FC2 test (64000 words)
                    default: begin M = 1 + ($random & 32'h7fffffff) % 130; Kw = 2 * (1 + ($random & 32'h7fffffff) % 32);
                                   N = 1 + ($random & 32'h7fffffff) % 70; end
                endcase
                if (at % 2 == 0) N = ((N + 3) / 4) * 4;   // 偶數的測試：N 是 4 的倍數，結果用 WB 寫回
                K = Kw * 4;
                ones = (at % 3) != 1;
                xa = 4096;
                wa = xa + M * K + 256;
                oa = (at == 2) ? (409600 + 992) : 409600;   // test unaligned-to-1KB boundary at at=2
                if (wa + N * K >= oa - 256) begin N = (oa - 256 - wa) / K - 1; end
                use_wb = (at % 2 == 0) && (N % 4 == 0);
                pmode = (at >= 4 && at != 12) ? (at % 4) : 0;
                for (s = 0; s < M * K; s = s + 1) mem[xa + s] = pat(pmode, 0);
                for (s = 0; s < N * K; s = s + 1) mem[wa + s] = pat(pmode, 1);
                T = (N + 23) / 24;
                npu_op(1, xa, M * Kw, r);
                // 這次的 requant 參數（每個 tile 都一樣）
                q_mult  = 32'sh40000000 + ($random & 32'h3fffffff);
                q_shift = -(($random & 32'h7fffffff) % 20);
                q_off   = ($random % 128);  q_min = -128;  q_max = 127;  q_rowen = 0;
                npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);
                npu_op(6, 32'h2002, q_off, r);   npu_op(6, 32'h2003, q_min, r);
                npu_op(6, 32'h2004, q_max, r);   npu_op(6, 32'h2005, 0, r);
                // prologue：tile 0 → bank 0
                lanes2 = (N < 24) ? N : 24;
                npu_op(2, wa, (lanes2 << 16) | Kw, r);
                npu_op(3, M | (ones << 16), Kw, r);
                for (tt = 0; tt < T; tt = tt + 1) begin
                    bk = tt & 1;
                    lanes2 = (N - tt * 24 < 24) ? N - tt * 24 : 24;
                    if (tt + 1 < T) begin
                        nt = (N - (tt + 1) * 24 < 24) ? N - (tt + 1) * 24 : 24;
                        if (at % 2) repeat ($random & 255) @(negedge clk);
                        npu_op(2, wa + (tt + 1) * 24 * K, (nt << 16) | Kw | ((bk ^ 1) << 24), r);
                        npu_op(3, M | (ones << 16) | ((bk ^ 1) << 18) | ((bk ^ 1) << 19), Kw, r);
                    end
                    // tile tt 的結果（bank bk），RUN(tt+1) 同時在跑
                    for (l = 0; l < lanes2; l = l + 1) begin
                        for (m = 0; m < M; m = m + 1) begin
                            sum = 0;
                            for (k = 0; k < K; k = k + 1)
                                sum = sum + $signed(mem[xa + m * K + k]) * $signed(mem[wa + (tt * 24 + l) * K + k]);
                            sumc[l][m] = sum;
                            if ((m % 7) == (l % 7)) begin   // 抽查 READ_C（全部都由 QSTART 檢查）
                                npu_op(4, m | (bk << 9), l, r);
                                achk = achk + 1;
                                if ($signed(r) !== sum) begin
                                    if (errors < 10) $display("ERROR async t=%0d tile=%0d n=%0d m=%0d: got %0d exp %0d",
                                                              at, tt, tt * 24 + l, m, $signed(r), sum);
                                    errors = errors + 1;
                                end
                            end
                        end
                        if (ones) begin
                            sumw = 0;
                            for (k = 0; k < K; k = k + 1) sumw = sumw + $signed(mem[wa + (tt * 24 + l) * K + k]);
                            npu_op(4, M | (bk << 9), l, r);
                            achk = achk + 1;
                            if ($signed(r) !== sumw) begin
                                if (errors < 10) $display("ERROR async ones t=%0d tile=%0d n=%0d: got %0d exp %0d",
                                                          at, tt, tt * 24 + l, $signed(r), sumw);
                                errors = errors + 1;
                            end
                        end
                    end
                    for (l = 0; l < 24; l = l + 1) begin
                        chanv[l] = $random % (1 << 22);
                        npu_op(6, l, chanv[l], r);
                    end
                    if (use_wb) begin
                        qlut_on = (at == 2) ? 1 : 0;
                        if (qlut_on) begin
                            for (s = 0; s < 256; s = s + 1) npu_op(6, 32'hB000 | s, qlut[s], r);
                        end
                        npu_op(6, 32'h2006, qlut_on, r);
                        for (l = 0; l < 24; l = l + 1) qcs_exp[l] = 0;
                        wr_ok = 1;
                        npu_op(6, 32'hA000, oa + tt * 24, r);           // addr
                        npu_op(6, 32'hA001, N, r);                      // stride
                        npu_op(6, 32'hA002, (lanes2 + 3) / 4, r);       // row_words
                        npu_op(6, 32'hA003, M, r);                      // rows
                        npu_op(5, M | (bk << 9), (lanes2 + 3) / 4, r);  // QSTART
                        npu_op(7, 2, 0, r);                             // STOP (waits for QSTART + WB)
                        wr_ok = 0;
                        for (m = 0; m < M; m = m + 1)
                            for (j = 0; j < lanes2; j = j + 1) begin
                                qv_exp = ref_q(sumc[j][m] + chanv[j]);
                                if (qlut_on) qv_exp = qlut[qv_exp + 128];
                                qcs_exp[j] = qcs_exp[j] + qv_exp;
                                achk = achk + 1;
                                if ($signed(mem[oa + m * N + tt * 24 + j]) !== qv_exp) begin
                                    if (errors < 10) $display("ERROR WB gemm t=%0d tile=%0d m=%0d lane=%0d got %0d exp %0d",
                                        at, tt, m, j, $signed(mem[oa + m * N + tt * 24 + j]), qv_exp);
                                    errors = errors + 1;
                                end
                            end
                        for (j = 0; j < lanes2; j = j + 1) begin
                            npu_op(4, (1 << 10), j, r);                 // READ_C q_csum
                            achk = achk + 1;
                            if ($signed(r) !== qcs_exp[j]) begin
                                if (errors < 10) $display("ERROR q_csum t=%0d tile=%0d lane=%0d got %0d exp %0d",
                                    at, tt, j, $signed(r), qcs_exp[j]);
                                errors = errors + 1;
                            end
                        end
                        if (qlut_on) npu_op(6, 32'h2006, 0, r);
                    end else begin
                    npu_op(5, M | (bk << 9), (lanes2 + 3) / 4, r);      // QSTART（bank bk）
                    for (m = 0; m < M; m = m + 1)
                        for (g = 0; g < 6; g = g + 1)
                            if (4 * g < lanes2) begin
                                if (at % 4 == 3) repeat ($random & 15) @(negedge clk);
                                npu_op(7, 1, 0, r);
                                for (j = 0; j < 4; j = j + 1)
                                    if (4 * g + j < lanes2) begin
                                        achk = achk + 1;
                                        if ($signed(r[j*8 +: 8]) !== ref_q(sumc[4*g+j][m] + chanv[4*g+j])) begin
                                            if (errors < 10) $display("ERROR async Q t=%0d tile=%0d m=%0d lane=%0d got %0d exp %0d",
                                                at, tt, m, 4*g+j, $signed(r[j*8 +: 8]), ref_q(sumc[4*g+j][m] + chanv[4*g+j]));
                                            errors = errors + 1;
                                        end
                                    end
                            end
                    end
                    npu_op(7, 2, 0, r);                                 // STOP
                end
                $display("async test %0d: M=%0d K=%0d N=%0d tiles=%0d ones=%0d wb=%0d errors=%0d", at, M, K, N, T, ones, use_wb, errors);
            end
            $display("async values checked: %0d", achk);
        end
        // ================= VEC：逐元素運算 =================
        begin : vec_tests
            integer vt, n, Ha, Pa, Hb, Pb, kind, e, ia, ib, ta, tb2, sv, nw, aa, bb, vchk, ob, vwb, rl, rchk;
            integer rexp [0:255];
            reg signed [31:0] tab1 [0:255];
            reg signed [31:0] tab2 [0:255];
            reg signed [7:0]  av, bv, expv;
            vchk = 0;  rchk = 0;
            for (vt = 0; vt < 16; vt = vt + 1) begin
                kind = vt % 4;
                case (vt / 4)
                    0: begin n = 2048; Ha = 1;   Pa = n;  Hb = 1;   Pb = n;  end   // 同形狀
                    1: begin n = 1500; Ha = 1;   Pa = n;  Hb = 1;   Pb = 1;  end   // b 是純量
                    2: begin n = 1250; Ha = 1;   Pa = n;  Hb = 1;   Pb = 125; end  // mask：每列 125
                    default: begin n = 1536; Ha = 512; Pa = 3; Hb = 1; Pb = 512; end // a 每列常數、b 週期 512
                endcase
                aa = 4096 * 2;  bb = 4096 * 6;      // A、B 在 DDR 的位置
                for (e = 0; e < Pa; e = e + 1) mem[aa + e] = $random;
                for (e = 0; e < Pb; e = e + 1) mem[bb + e] = $random;
                // 參數
                q_mult  = 32'sh40000000 + ($random & 32'h3fffffff);
                q_shift = (kind == 2) ? -(($random & 32'h7fffffff) % 8) : -(10 + (($random & 32'h7fffffff) % 20));
                q_off   = ($random % 128);
                q_min   = -128;  q_max = 127;
                npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);
                npu_op(6, 32'h2002, q_off, r);   npu_op(6, 32'h2003, q_min, r);
                npu_op(6, 32'h2004, q_max, r);
                for (e = 0; e < 256; e = e + 1) begin
                    if (kind == 2) begin tab1[e] = (e - 128) + ($random % 128); tab2[e] = (e - 128) + ($random % 128); end
                    else begin tab1[e] = $random % (1 << 26); tab2[e] = $random % (1 << 26); end
                    if (kind == 3) begin tab1[e] = tab1[e] % (1 << 14); tab2[e] = tab2[e] % (1 << 14); end
                    npu_op(6, 32'h3000 | e, tab1[e], r);
                    npu_op(6, 32'h4000 | e, tab2[e], r);
                end
                npu_op(6, 32'h5000, kind, r);
                npu_op(6, 32'h5001, Ha, r);  npu_op(6, 32'h5002, Pa, r);
                npu_op(6, 32'h5003, Hb, r);  npu_op(6, 32'h5004, Pb, r);
                // 列總和：列長 rl（n 的因數），每 4 個測試換一種
                case (vt % 4)
                    0: rl = (n % 512 == 0) ? 512 : 125;
                    1: rl = (n % 100 == 0) ? 100 : 125;
                    2: rl = 0;                               // 關閉
                    default: rl = (n % 8 == 0) ? 8 : 125;    // 列多（> 256 列時只存前 256 列）
                endcase
                if (n % 125 == 0 && rl == 512) rl = 125;
                npu_op(6, 32'h5005, rl, r);
                for (e = 0; e < 256; e = e + 1) rexp[e] = 0;
                npu_op(1, aa, (Pa + 3) / 4, r);                 // A → X_mem
                npu_op(1, bb, ((Pb + 3) / 4) | 32'h80000000, r);  // B → B_mem
                nw = (n + 3) / 4;
                vwb = (n % 4 == 0) && (vt % 2 == 1);
                ob = 163840;
                npu_op(6, 32'h5006, 0, r);
                npu_op(6, 32'h5007, n, r);
                if (vwb) begin
                    mem[ob + n] = 8'h5a;  mem[ob + n + 1] = 8'h5a;  mem[ob + n + 2] = 8'h5a;  mem[ob + n + 3] = 8'h5a;
                    wr_ok = 1;
                    npu_op(6, 32'hA000, ob, r);  npu_op(6, 32'hA001, 0, r);
                    npu_op(6, 32'hA002, nw, r);  npu_op(6, 32'hA003, 1, r);
                end
                npu_op(7, 0, 0, r);                             // START
                if (vwb) begin npu_op(7, 2, 0, r); wr_ok = 0; end   // STOP (waits for VEC + WB)
                for (e = 0; e < n; e = e + 1) begin
                    if (vwb) r[(e%4)*8 +: 8] = mem[ob + e];
                    else if (e % 4 == 0) begin
                        if (vt % 2) repeat ($random & 31) @(negedge clk);   // 慢慢讀
                        npu_op(7, 1, 0, r);
                    end
                    ia = (e / Ha) % Pa;  ib = (e / Hb) % Pb;
                    av = mem[aa + ia];  bv = mem[bb + ib];
                    ta = tab1[av + 128];  tb2 = tab2[bv + 128];
                    case (kind)
                        0: sv = ta + tb2;
                        1: sv = ta - tb2;
                        2: sv = ta * tb2;
                        default: sv = (ta - tb2) * (ta - tb2);
                    endcase
                    expv = ref_q(sv);
                    vchk = vchk + 1;
                    if (rl != 0 && e / rl < 256) rexp[e / rl] = rexp[e / rl] + expv;
                    if ($signed(r[(e%4)*8 +: 8]) !== expv) begin
                        if (errors < 10) $display("ERROR VEC t=%0d kind=%0d e=%0d got %0d exp %0d", vt, kind, e,
                                                  $signed(r[(e%4)*8 +: 8]), expv);
                        errors = errors + 1;
                    end
                end
                if (vwb && (mem[ob + n] !== 8'h5a || mem[ob + n + 1] !== 8'h5a || mem[ob + n + 2] !== 8'h5a)) begin
                    $display("ERROR VEC WB wrote past the end (n=%0d)", n);  errors = errors + 1;
                end
                npu_op(7, 2, 0, r);                             // STOP
                if (rl != 0)
                    for (e = 0; e < n / rl && e < 256; e = e + 1) begin
                        npu_op(7, 3, e, r);                     // READ_RSUM
                        rchk = rchk + 1;
                        if ($signed(r) !== rexp[e]) begin
                            if (errors < 10) $display("ERROR RSUM t=%0d rl=%0d row=%0d got %0d exp %0d", vt, rl, e, $signed(r), rexp[e]);
                            errors = errors + 1;
                        end
                    end
                $display("vec test %0d: kind=%0d n=%0d Ha=%0d Pa=%0d Hb=%0d Pb=%0d last VEC read %0d cycles errors=%0d",
                         vt, kind, n, Ha, Pa, Hb, Pb, cyc, errors);
            end
            $display("VEC elements checked: %0d, row sums checked: %0d", vchk, rchk);
        end
        // ================= VEC keep / no-FIFO, LayerNorm tail (kind 4) =================
        begin : ln_tests
            integer lt, n, C, R, e, c, rr, aa, bb, kchk, lchk, rchk2, ta, tb2, sv;
            integer clg, clx, clm, clb, clo;
            integer rexp [0:255];
            reg signed [31:0] tab1 [0:255];
            reg signed [31:0] tab2 [0:255];
            reg signed [31:0] lT [0:255];
            reg signed [31:0] lC [0:511];
            reg signed [7:0]  lrs [0:255];
            reg signed [7:0]  lmn [0:255];
            reg signed [7:0]  keepv [0:4095];
            reg signed [7:0]  av, bv, expv, gv, xmv, mmv, bbv;
            reg signed [31:0] P [0:31];
            kchk = 0;  lchk = 0;  rchk2 = 0;  clg = 0;  clx = 0;  clm = 0;  clb = 0;  clo = 0;
            for (lt = 0; lt < 6; lt = lt + 1) begin
                // ---- keep: ADD results go to B_mem (no-FIFO, engine stops after n), row sums too ----
                n = 2048;  aa = 4096 * 2;  bb = 4096 * 6;
                for (e = 0; e < n; e = e + 1) begin mem[aa + e] = $random; mem[bb + e] = $random; end
                q_mult = 32'sh40000000 + ($random & 32'h3fffffff);  q_shift = -(10 + (($random & 32'h7fffffff) % 20));
                q_off = ($random % 128);  q_min = -128;  q_max = 127;
                npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);  npu_op(6, 32'h2002, q_off, r);
                npu_op(6, 32'h2003, q_min, r);   npu_op(6, 32'h2004, q_max, r);
                for (e = 0; e < 256; e = e + 1) begin
                    tab1[e] = $random % (1 << 26);  tab2[e] = $random % (1 << 26);
                    npu_op(6, 32'h3000 | e, tab1[e], r);  npu_op(6, 32'h4000 | e, tab2[e], r);
                end
                npu_op(6, 32'h5000, 0, r);
                npu_op(6, 32'h5001, 1, r);  npu_op(6, 32'h5002, n, r);  npu_op(6, 32'h5003, 1, r);  npu_op(6, 32'h5004, n, r);
                npu_op(6, 32'h5005, 512, r);
                npu_op(6, 32'h5006, 3, r);  npu_op(6, 32'h5007, n, r);      // no-FIFO + keep，N = n
                npu_op(1, bb, (n / 4) | 32'h80000000, r);
                npu_op(1, aa, (n / 4) | 32'h40000000, r);                     // a, async load
                npu_op(7, 0, 0, r);  npu_op(7, 2, 0, r);                     // START, STOP (waits for the end)
                for (e = 0; e < 256; e = e + 1) rexp[e] = 0;
                for (e = 0; e < n; e = e + 1) begin
                    av = mem[aa + e];  bv = mem[bb + e];
                    keepv[e] = ref_q(tab1[av + 128] + tab2[bv + 128]);
                    rexp[e / 512] = rexp[e / 512] + keepv[e];
                end
                for (e = 0; e < n / 512; e = e + 1) begin
                    npu_op(7, 3, e, r);  rchk2 = rchk2 + 1;
                    if ($signed(r) !== rexp[e]) begin
                        if (errors < 10) $display("ERROR keep RSUM row=%0d got %0d exp %0d", e, $signed(r), rexp[e]);
                        errors = errors + 1;
                    end
                end
                // ---- B_mem kept: squared diff (no-FIFO) row sums only, a = one value per row, b = B_mem (not reloaded) ----
                q_mult = 32'sh40000000 + ($random & 32'h3fffffff);  q_shift = -(12 + (($random & 32'h7fffffff) % 6));
                q_off = -128;  npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);  npu_op(6, 32'h2002, q_off, r);
                for (e = 0; e < 256; e = e + 1) begin
                    tab1[e] = $random % (1 << 12);  tab2[e] = $random % (1 << 12);
                    npu_op(6, 32'h3000 | e, tab1[e], r);  npu_op(6, 32'h4000 | e, tab2[e], r);
                end
                for (e = 0; e < 4; e = e + 1) mem[aa + e] = $random;
                npu_op(6, 32'h5000, 3, r);
                npu_op(6, 32'h5001, 512, r);  npu_op(6, 32'h5002, 4, r);
                npu_op(6, 32'h5006, 1, r);                                   // no-FIFO
                npu_op(1, aa, 1, r);
                npu_op(7, 0, 0, r);  npu_op(7, 2, 0, r);
                for (e = 0; e < 256; e = e + 1) rexp[e] = 0;
                for (e = 0; e < n; e = e + 1) begin
                    av = mem[aa + e / 512];
                    sv = tab1[av + 128] - tab2[keepv[e] + 128];
                    rexp[e / 512] = rexp[e / 512] + ref_q(sv * sv);
                    kchk = kchk + 1;
                end
                for (e = 0; e < n / 512; e = e + 1) begin
                    npu_op(7, 3, e, r);  rchk2 = rchk2 + 1;
                    if ($signed(r) !== rexp[e]) begin
                        if (errors < 10) $display("ERROR resident-B RSUM row=%0d got %0d exp %0d", e, $signed(r), rexp[e]);
                        errors = errors + 1;
                    end
                end
                // ---- LayerNorm tail: a = gamma (per column), b = x (B_mem), lnR = per-row {rs, mean} ----
                C = (lt % 2) ? 64 : 512;  R = (lt % 2) ? 37 : 8;  n = C * R;
                if (lt == 5) begin C = 512; R = 125; n = C * R; end
                for (e = 0; e < C; e = e + 1) mem[aa + e] = $random;           // gamma
                for (e = 0; e < n; e = e + 1) mem[bb + e] = $random;           // x
                for (e = 0; e < 32; e = e + 1) P[e] = 0;
                for (e = 0; e < 3; e = e + 1) begin                            // g、xm、mm：MUL
                    P[8*e]   = 32'sh40000000 + ($random & 32'h3fffffff);
                    P[8*e+1] = -((($random & 32'h7fffffff) % 5) + 5 + 2 * (e != 0));
                    P[8*e+2] = $random % 100;
                    P[8*e+3] = (lt == 2) ? -100 : -128;
                    P[8*e+4] = (lt == 2) ? 90 : 127;
                    P[8*e+5] = (($random & 32'h7fffffff) % 256) - 127;
                    P[8*e+6] = (($random & 32'h7fffffff) % 256) - 127;
                end
                P[24] = 32'sh40000000 + ($random & 32'h3fffffff);              // bb: output requant of the SUB
                P[25] = -(8 + (($random & 32'h7fffffff) % 8));
                P[26] = $random % 100;  P[27] = -128;  P[28] = 127;
                if (lt == 4) P[25] = 2;                                        // also test a left shift
                for (e = 0; e < 29; e = e + 1) if (e % 8 != 7) npu_op(6, 32'h6000 | e, P[e], r);
                for (e = 0; e < 256; e = e + 1) begin
                    lT[e] = (lt == 4) ? ($random % (1 << 12)) : ($random % (1 << 20));  npu_op(6, 32'h7000 | e, lT[e], r);
                    tab1[e] = $random % (1 << 26);  tab2[e] = $random % (1 << 26);
                    npu_op(6, 32'h3000 | e, tab1[e], r);  npu_op(6, 32'h4000 | e, tab2[e], r);
                end
                for (c = 0; c < C; c = c + 1) begin
                    lC[c] = (lt == 4) ? ($random % (1 << 12)) : ($random % (1 << 20));  npu_op(6, 32'h8000 | c, lC[c], r);
                end
                for (rr = 0; rr < R; rr = rr + 1) begin
                    lrs[rr] = $random;  lmn[rr] = $random;
                    npu_op(6, 32'h9000 | rr, {16'd0, lrs[rr], lmn[rr]}, r);
                end
                q_mult = 32'sh40000000 + ($random & 32'h3fffffff);  q_shift = -(10 + (($random & 32'h7fffffff) % 20));
                q_off = $random % 128;  q_min = -128;  q_max = 127;
                npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);  npu_op(6, 32'h2002, q_off, r);
                npu_op(6, 32'h5000, 4, r);
                npu_op(6, 32'h5001, 1, r);  npu_op(6, 32'h5002, C, r);  npu_op(6, 32'h5003, 1, r);  npu_op(6, 32'h5004, n, r);
                npu_op(6, 32'h5005, 0, r);  npu_op(6, 32'h5006, 0, r);  npu_op(6, 32'h5007, n, r);
                npu_op(1, bb, (n / 4) | 32'h80000000, r);
                npu_op(1, aa, (C / 4) | 32'h40000000, r);
                if (lt % 2 == 1) begin
                    wr_ok = 1;
                    npu_op(6, 32'hA000, 163840, r);
                    npu_op(6, 32'hA001, 0, r);
                    npu_op(6, 32'hA002, n / 4, r);
                    npu_op(6, 32'hA003, 1, r);
                end
                npu_op(7, 0, 0, r);
                if (lt % 2 == 1) begin npu_op(7, 2, 0, r); wr_ok = 0; end
                for (e = 0; e < n; e = e + 1) begin
                    if (lt % 2 == 1) r[(e%4)*8 +: 8] = mem[163840 + e];
                    else if (e % 4 == 0) begin
                        npu_op(7, 1, 0, r);
                    end
                    c = e % C;  rr = e / C;
                    av = mem[aa + c];  bv = mem[bb + e];
                    gv  = ref_g(($signed(lrs[rr]) + P[5]) * (av + P[6]), P[0], P[1], P[2], P[3], P[4]);
                    xmv = ref_g((bv + P[13]) * (gv + P[14]), P[8], P[9], P[10], P[11], P[12]);
                    mmv = ref_g(($signed(lmn[rr]) + P[21]) * (gv + P[22]), P[16], P[17], P[18], P[19], P[20]);
                    bbv = ref_g(lC[c] - lT[mmv + 128], P[24], P[25], P[26], P[27], P[28]);
                    expv = ref_q(tab1[xmv + 128] + tab2[bbv + 128]);
                    lchk = lchk + 1;
                    if (gv == P[3] || gv == P[4]) clg = clg + 1;
                    if (xmv == P[11] || xmv == P[12]) clx = clx + 1;
                    if (mmv == P[19] || mmv == P[20]) clm = clm + 1;
                    if (bbv == P[27] || bbv == P[28]) clb = clb + 1;
                    if (expv == -128 || expv == 127) clo = clo + 1;
                    if ($signed(r[(e%4)*8 +: 8]) !== expv) begin
                        if (errors < 10) $display("ERROR LN t=%0d e=%0d got %0d exp %0d (g %0d xm %0d mm %0d bb %0d)", lt, e,
                                                  $signed(r[(e%4)*8 +: 8]), expv, gv, xmv, mmv, bbv);
                        errors = errors + 1;
                    end
                end
                npu_op(7, 2, 0, r);
                $display("ln test %0d: C=%0d R=%0d errors=%0d", lt, C, R, errors);
            end
            $display("keep checked: %0d, LN elements checked: %0d, row sums checked: %0d", kchk, lchk, rchk2);
            $display("LN values at a clamp bound: g %0d, xm %0d, mm %0d, bb %0d, out %0d (of %0d)", clg, clx, clm, clb, clo, lchk);
        end
        // ================= SMX：int8 softmax =================
        begin : smx_tests
            integer st, L, R, n, e, rr, c, xa2, sum_ref, nw, schk, dd, in_rkp, sm_in_pad4_on;
            reg [31:0] expT [0:255];
            reg [31:0] accT [0:255];
            reg [7:0]  mxv  [0:1023];
            reg [30:0] scv  [0:1023];
            reg [4:0]  exv  [0:1023];
            reg signed [7:0] xv, mxr;
            reg [63:0] p;
            reg [31:0] h, msk, rres, o, expo;
            schk = 0;
            for (st = 0; st < 15; st = st + 1) begin
                case (st)
                    0: begin L = 125; R = 8;    end   // 一個 head 的幾列
                    1: begin L = 1;   R = 5;    end
                    2: begin L = 511; R = 2;    end
                    3: begin L = 125; R = 1024; end   // 整個 attention 張量（8 head × 125 列）
                    4: begin L = 7;   R = 3;    end
                    10: begin L = 125; R = 8;   end   // sm_pad4 = 1 test (Kp = 128)
                    11: begin L = 125; R = 8;   end   // sm_in_pad4 = 1 + sm_pad4 = 1 test
                    12: begin L = 125; R = 8;   end   // sm_pad4 = 1, padding bytes -128 (3, 2, 1 of them)
                    13: begin L = 126; R = 9;   end
                    14: begin L = 127; R = 8;   end
                    default: begin L = 1 + ($random & 32'h7fffffff) % 200; R = 1 + ($random & 32'h7fffffff) % 60; end
                endcase
                sm_in_pad4_on = (st == 11) ? 1 : 0;
                in_rkp = sm_in_pad4_on ? ((L + 3) & ~3) : L;
                n = L * R;
                xa2 = 4096;
                for (e = 0; e < R * in_rkp; e = e + 1) begin
                    // Put extreme padding values (127) in padding tail on st=11 to prove ignored!
                    if (sm_in_pad4_on && (e % in_rkp) >= L) mem[xa2 + e] = 8'sd127;
                    else if (st % 3 == 0) mem[xa2 + e] = ($random % 20) - 30;
                    else mem[xa2 + e] = $random;
                end
                // 表格：expT 單調遞減、超過有效範圍填 0；accT 在 2^19 以內
                dd = 100 + ($random & 32'h7fffffff) % 157;   // 有效的 d 個數
                for (e = 0; e < 256; e = e + 1) begin
                    expT[e] = (e < dd) ? (32'h7fffffff >> (e / 16)) - (($random & 32'hffff)) : 32'd0;
                    accT[e] = (e < dd) ? (32'h80000 >> (e / 16)) - (e < 16 ? 0 : ($random & 32'hff)) : 32'd0;
                    npu_op(0, 32'h50000000 | e, expT[e], r);
                    npu_op(0, 32'h50000100 | e, accT[e], r);
                end
                npu_op(1, xa2, ((R * in_rkp) + 3) / 4, r);             // 資料 → X_mem
                npu_op(0, (sm_in_pad4_on ? 32'h11000000 : 32'h10000000) | L, R, r);  // START_A
                for (rr = 0; rr < R; rr = rr + 1) begin
                    mxr = -128;
                    for (c = 0; c < L; c = c + 1) begin
                        xv = mem[xa2 + rr * in_rkp + c];
                        if (xv > mxr) mxr = xv;
                    end
                    mxv[rr] = mxr;
                    sum_ref = 0;
                    for (c = 0; c < L; c = c + 1) begin
                        xv = mem[xa2 + rr * in_rkp + c];
                        sum_ref = sum_ref + accT[(mxr - xv) & 8'hff];
                    end
                    if (st % 2) repeat ($random & 63) @(negedge clk);
                    npu_op(0, 32'h20000000, rr, r);                 // READ_SUM
                    schk = schk + 1;
                    if (r !== sum_ref) begin
                        if (errors < 10) $display("ERROR SMX sum st=%0d row=%0d got %0d exp %0d", st, rr, r, sum_ref);
                        errors = errors + 1;
                    end
                    scv[rr] = 31'h40000000 + ($random & 32'h3fffffff);
                    exv[rr] = 20 + ($random & 32'h7fffffff) % 12;
                    npu_op(0, 32'h30000000 | (exv[rr] << 16) | rr, scv[rr], r);   // SET_ROW
                end
                if (st >= 10 || ((n % 4 == 0) && (st % 2 == 0))) begin : smx_wb_blk
                    integer sw_words, rkp, col;
                    rkp = (st >= 10) ? ((L + 3) & ~3) : 0;
                    sw_words = (st >= 10) ? (R * (rkp / 4)) : (n / 4);
                    mem[133120 + sw_words * 4] = 8'h5a;
                    wr_ok = 1;
                    npu_op(6, 32'hA000, 133120, r);  npu_op(6, 32'hA001, 0, r);
                    npu_op(6, 32'hA002, sw_words, r);  npu_op(6, 32'hA003, 1, r);
                    npu_op(0, (st >= 12) ? 32'h40000003 : (st >= 10) ? 32'h40000001 : 32'h40000000, 0, r);   // START_B
                    npu_op(7, 2, 0, r);                                          // STOP
                    wr_ok = 0;
                    if (st >= 10) begin
                        for (rr = 0; rr < R; rr = rr + 1) begin
                            for (c = 0; c < rkp; c = c + 1) begin
                                schk = schk + 1;
                                if (c < L) begin
                                    xv = mem[xa2 + rr * in_rkp + c];
                                    mxr = mxv[rr];
                                    expo = expT[(mxr - xv) & 8'hff];
                                    p = expo * scv[rr] + 64'd1073741824;
                                    h = p[62:31];
                                    msk = (32'd1 << exv[rr]) - 1;
                                    rres = (h >> exv[rr]) + (((h & msk) > (msk >> 1)) ? 1 : 0);
                                    o = rres - 128;
                                    if ($signed(o) > 127) o = 127;
                                end else o = (st >= 12) ? -128 : 0;
                                if (mem[133120 + rr * rkp + c] !== o[7:0]) begin
                                    if (errors < 10) $display("ERROR SMX pad4 r=%0d c=%0d got %0d exp %0d",
                                                              rr, c, $signed(mem[133120 + rr * rkp + c]), $signed(o[7:0]));
                                    errors = errors + 1;
                                end
                            end
                        end
                    end else begin
                        for (e = 0; e < n; e = e + 1) begin
                            rr = e / L;
                            xv = mem[xa2 + e];
                            mxr = mxv[rr];
                            expo = expT[(mxr - xv) & 8'hff];
                            p = expo * scv[rr] + 64'd1073741824;
                            h = p[62:31];
                            msk = (32'd1 << exv[rr]) - 1;
                            rres = (h >> exv[rr]) + (((h & msk) > (msk >> 1)) ? 1 : 0);
                            o = rres - 128;
                            if ($signed(o) > 127) o = 127;
                            schk = schk + 1;
                            if (mem[133120 + e] !== o[7:0]) begin
                                if (errors < 10) $display("ERROR SMX WB st=%0d e=%0d got %0d exp %0d", st, e,
                                                          $signed(mem[133120 + e]), $signed(o[7:0]));
                                errors = errors + 1;
                            end
                        end
                    end
                    if (mem[133120 + sw_words * 4] !== 8'h5a) begin
                        $display("ERROR SMX WB wrote past end st=%0d", st); errors = errors + 1;
                    end
                end else begin
                npu_op(0, 32'h40000000, 0, r);                      // START_B
                for (e = 0; e < n; e = e + 1) begin
                    if (e % 4 == 0) npu_op(7, 1, 0, r);
                    rr = e / L;
                    xv = mem[xa2 + e];
                    mxr = mxv[rr];
                    expo = expT[(mxr - xv) & 8'hff];
                    p = expo * scv[rr] + 64'd1073741824;
                    h = p[62:31];
                    msk = (32'd1 << exv[rr]) - 1;
                    rres = (h >> exv[rr]) + (((h & msk) > (msk >> 1)) ? 1 : 0);
                    o = rres - 128;
                    if ($signed(o) > 127) o = 127;
                    schk = schk + 1;
                    if (r[(e%4)*8 +: 8] !== o[7:0]) begin
                        if (errors < 10) $display("ERROR SMX out st=%0d e=%0d got %0d exp %0d", st, e,
                                                  $signed(r[(e%4)*8 +: 8]), $signed(o[7:0]));
                        errors = errors + 1;
                    end
                end
                npu_op(7, 2, 0, r);                                 // STOP
                end
                $display("smx test %0d: L=%0d rows=%0d valid_d=%0d errors=%0d", st, L, R, dd, errors);
            end
            $display("SMX values checked: %0d", schk);
        end
        // ================= FC column skip: packing LOAD_X + gathering LOAD_W =================
        // Same order as npu_gemm_skip_s8: groups of tiles share a W bank, RUN starts at a word pair base.
        end   // !skip_only
        begin : skip_tests
            integer st, T, tt, grp, per, pairs, kept, cb, n1, lanes2, schk, dens, wt, oa, nal, sf, se;
            reg [2047:0] alv;
            reg [31:0]   al_exp;
            reg signed [7:0] ev;
            integer      kidx [0:2047];
            schk = 0;  nal = 0;
            // W must hold something: the unused bytes of the last word pair are read (and cancel)
            for (s = 0; s < 24 * 2048; s = s + 1) mem[4096 + s] = $random;
            npu_op(2, 4096, (24 << 16) | 512, r);  npu_op(2, 4096, (1 << 24) | (24 << 16) | 512, r);
            ar_cap = 8;
            if (!$value$plusargs("skip_from=%d", sf)) sf = 0;     // +skip_only +skip_from=a +skip_to=b: run a part
            if (!$value$plusargs("skip_to=%d", se)) se = 26;
            for (st = sf; st < se; st = st + 1) begin
                case (st)
                    0: begin M = 125; K = 2048; N = 28;  dens = 39; end
                    1: begin M = 1;   K = 2048; N = 512; dens = 6;  end
                    2: begin M = 3;   K = 2048; N = 56;  dens = 100; end   // nothing dropped: 256 pairs
                    3: begin M = 2;   K = 64;   N = 512; dens = 0;  end    // one column left
                    4: begin M = 125; K = 256;  N = 128; dens = 50; end
                    5: begin M = 126; K = 32;   N = 200; dens = 60; end
                    default: begin M = 1 + ($random & 32'h7fffffff) % 40; K = 32 * (1 + ($random & 32'h7fffffff) % 16);
                                   N = 4 * (1 + ($random & 32'h7fffffff) % 128); dens = ($random & 32'h7fffffff) % 101; end
                endcase
                xa = 4096;
                wt = 524288;
                oa = 2097152 - 65536 - 4096 + 4 * (st % 9);
                for (s = 0; s < 2048; s = s + 1) alv[s] = (s < K) && (($random & 32'h7fffffff) % 100 < dens);
                if (alv == 0) alv[($random & 32'h7fffffff) % K] = 1'b1;
                kept = 0;
                for (s = 0; s < K; s = s + 1) if (alv[s]) begin kidx[kept] = s;  kept = kept + 1; end
                for (m = 0; m < M; m = m + 1)
                    for (k = 0; k < K; k = k + 1) mem[xa + m * K + k] = alv[k] ? $random : 8'h80;
                for (k = 0; k < K; k = k + 1)
                    for (s = 0; s < N; s = s + 1) mem[wt + k * 512 + s] = pat(st % 3 == 2 ? 2 : 0, 1);
                pairs = (kept + 7) / 8;
                per = 256 / pairs;  if (per > 21) per = 21;
                T = (N + 23) / 24;
                for (s = 0; s < 64; s = s + 1) npu_op(6, 32'hC000 | s, alv[s*32 +: 32], r);
                npu_op(6, 32'hC040, K / 4 - 1, r);
                q_mult  = 32'sh40000000 + ($random & 32'h3fffffff);
                q_shift = -(8 + ($random & 32'h7fffffff) % 8);
                q_off   = (st % 2) ? -128 : $random % 100;  q_min = (st % 2) ? q_off : -128;  q_max = 127;  q_rowen = 0;
                npu_op(6, 32'h2000, q_mult, r);  npu_op(6, 32'h2001, q_shift, r);
                npu_op(6, 32'h2002, q_off, r);   npu_op(6, 32'h2003, q_min, r);
                npu_op(6, 32'h2004, q_max, r);   npu_op(6, 32'h2005, 0, r);  npu_op(6, 32'h2006, 0, r);
                npu_op(1, xa, (M * (K / 4)) | (1 << 29), r);
                for (tt = -1; tt < T; tt = tt + 1) begin
                    // tile tt+1 starts; the first tile of a group also loads the next group
                    if (tt == -1) begin
                        n1 = (per * 24 < N) ? per * 24 : N;
                        npu_op(2, wt, (32'd1 << 31) | ((n1 / 4) << 16) | pairs, r);
                    end
                    if (tt + 1 < T) begin
                        cb = (tt + 1) & 1;  grp = (tt + 1) / per;
                        if (st % 3 == 1) repeat ($random & 63) @(negedge clk);
                        npu_op(3, M | (1 << 16) | ((grp & 1) << 18) | (cb << 19), (2 * pairs) | ((((tt + 1) % per) * pairs) << 16), r);
                        if ((tt + 1) % per == 0 && (grp + 1) * per < T) begin
                            n0 = (grp + 1) * per * 24;
                            n1 = (n0 + per * 24 < N) ? n0 + per * 24 : N;
                            npu_op(2, wt + n0, (32'd1 << 31) | (((grp + 1) & 1) << 24) | (((n1 - n0) / 4) << 16) | pairs, r);
                        end
                    end
                    if (tt >= 0) begin
                        lanes2 = (N - tt * 24 < 24) ? N - tt * 24 : 24;
                        for (l = 0; l < lanes2; l = l + 1) begin
                            chanv[l] = $random % (1 << 16);
                            npu_op(4, M | ((tt & 1) << 9), l, r);
                            npu_op(6, l, chanv[l] + 128 * $signed(r), r);
                        end
                        wr_ok = 1;
                        npu_op(6, 32'hA000, oa + tt * 24, r);  npu_op(6, 32'hA001, N, r);
                        npu_op(6, 32'hA002, lanes2 / 4, r);    npu_op(6, 32'hA003, M, r);
                        npu_op(5, M | ((tt & 1) << 9), lanes2 / 4, r);
                        npu_op(7, 2, 0, r);
                        wr_ok = 0;
                        npu_op(4, 1 << 10, 31, r);
                        al_exp = 0;
                        for (l = 0; l < lanes2; l = l + 1)
                            for (m = 0; m < M; m = m + 1) begin
                                sum = chanv[l];     // the dropped columns are all -128: they add 0
                                for (k = 0; k < kept; k = k + 1)
                                    sum = sum + ($signed(mem[xa + m * K + kidx[k]]) + 128) * $signed(mem[wt + kidx[k] * 512 + tt * 24 + l]);
                                ev = ref_q(sum);
                                if (ev != -8'sd128) al_exp[l] = 1'b1;
                                schk = schk + 1;
                                if ($signed(mem[oa + m * N + tt * 24 + l]) !== ev) begin
                                    if (errors < 10) $display("ERROR SKIP st=%0d tile=%0d m=%0d lane=%0d got %0d exp %0d", st, tt, m, l,
                                                              $signed(mem[oa + m * N + tt * 24 + l]), ev);
                                    errors = errors + 1;
                                end
                            end
                        for (l = 0; l < 24; l = l + 1) if (l < lanes2 && !al_exp[l]) nal = nal + 1;
                        if (r !== al_exp) begin
                            if (errors < 10) $display("ERROR SKIP alive st=%0d tile=%0d got %h exp %h", st, tt, r, al_exp);
                            errors = errors + 1;
                        end
                    end
                end
                $display("skip test %0d: M=%0d K=%0d kept=%0d N=%0d tiles/group=%0d errors=%0d", st, M, K, kept, N, per, errors);
            end
            $display("SKIP values checked: %0d, all -128 output channels: %0d", schk, nal);
            ar_cap = 3;
        end
        $display("WB beats written: %0d, max outstanding writes: %0d", n_wbeats, max_outst);
        $display("max outstanding read bursts: %0d", max_ar);
        if (errors == 0) $display("ALL PASS"); else $display("FAILED: %0d errors", errors);
        $finish;
    end
endmodule
