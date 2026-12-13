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

    NPU dut (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(rs1), .rs2_i(rs2), .NPU_out(npu_out), .NPU_start(start), .NPU_done(done),
        .funct3_i(f3), .funct7_i(32'd0),
        .M_AXI_AWADDR(), .M_AXI_AWLEN(), .M_AXI_AWSIZE(), .M_AXI_AWBURST(), .M_AXI_AWLOCK(),
        .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(awvalid), .M_AXI_AWREADY(1'b1),
        .M_AXI_WDATA(), .M_AXI_WSTRB(), .M_AXI_WLAST(), .M_AXI_WVALID(wvalid), .M_AXI_WREADY(1'b1),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(1'b0), .M_AXI_BREADY(),
        .M_AXI_ARADDR(araddr), .M_AXI_ARLEN(arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(arvalid), .M_AXI_ARREADY(arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(rlast),
        .M_AXI_RVALID(rvalid), .M_AXI_RREADY(rready)
    );

    // ---- DDR 模型：byte 陣列，256KB ----
    localparam MEMB = 262144;
    reg [7:0] mem [0:MEMB-1];

    // AXI read slave：收位址 → 隨機延遲 → 一拍一拍吐資料（RVALID 也會隨機斷）
    reg [31:0] cur_addr;  reg [8:0] beats_left;  reg busy;
    integer errors = 0;
    always @(posedge clk) begin
        if (!rst_n) begin
            arready <= 0; rvalid <= 0; rlast <= 0; busy <= 0;
        end else begin
            arready <= !busy && ($random & 1);
            if (arvalid && arready && !busy) begin
                if ((araddr[11:0] + (arlen + 1) * 4) > 4096) begin
                    $display("ERROR: burst crosses 4KB: addr=%h len=%d", araddr, arlen); errors = errors + 1;
                end
                if (araddr[1:0] != 0) begin $display("ERROR: unaligned AR %h", araddr); errors = errors + 1; end
                cur_addr <= araddr;  beats_left <= arlen + 1;  busy <= 1;  arready <= 0;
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
            if (awvalid || wvalid) begin $display("ERROR: NPU wrote"); errors = errors + 1; end
        end
    endtask

    integer t, M, K, Kw, N, lanes, n0, l, m, k, xa, wa, ones;
    // ---- requant reference (gemmlowp form: sign-dependent nudge, truncating divide) ----
    reg signed [31:0] q_mult, q_shift, q_off, q_min, q_max;
    reg signed [31:0] chanv [0:15];
    reg signed [31:0] rowv [0:511];
    reg               q_rowen;
    integer           g, j, sumc [0:15][0:511];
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
    integer s, sum, sumw;
    reg [31:0] r;
    integer run_cycles;

    initial begin
        start = 0;  f3 = 0;  rs1 = 0;  rs2 = 0;
        repeat (5) @(negedge clk);
        rst_n = 1;

        for (t = 0; t < 40; t = t + 1) begin
            // 隨機尺寸（前幾個固定成邊界情況）
            case (t)
                0: begin M = 1;   Kw = 1;   N = 1;  end
                1: begin M = 3;   Kw = 2;   N = 16; end
                2: begin M = 125; Kw = 16;  N = 20; end
                3: begin M = 2;   Kw = 512; N = 3;  end
                4: begin M = 125; Kw = 32;  N = 125; end
                default: begin M = 1 + ($random & 32'h7f) % 130; Kw = 1 + ($random & 32'hff) % 64; N = 1 + ($random & 32'h3f); end
            endcase
            K = Kw * 4;
            ones = (t % 3) != 1;
            // 位址：4 byte 對齊，故意不對齊 1KB / 4KB
            xa = (($random & 32'h3ff) * 4) + 4096;
            wa = xa + M * K + (($random & 32'hff) * 4);
            if (wa + N * K >= MEMB) wa = 4096 * 8;
            if (xa + M * K >= wa) xa = 0;    // 太大時從 0 開始
            for (s = 0; s < M * K; s = s + 1) mem[xa + s] = $random;
            for (s = 0; s < N * K; s = s + 1) mem[wa + s] = $random;

            npu_op(1, xa, M * Kw, r);
            for (n0 = 0; n0 < N; n0 = n0 + 16) begin
                lanes = (N - n0 < 16) ? N - n0 : 16;
                npu_op(2, wa + n0 * K, (lanes << 16) | Kw, r);
                npu_op(3, M | (ones << 16), Kw, r);
                run_cycles = cyc;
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
                for (l = 0; l < 16; l = l + 1) begin
                    chanv[l] = $random % (1 << 22);
                    npu_op(6, l, chanv[l], r);
                end
                if (q_rowen) for (m = 0; m < M; m = m + 1) begin
                    rowv[m] = $random % (1 << 20);
                    npu_op(6, 32'h1000 | m, rowv[m], r);
                end
                npu_op(5, M, (lanes + 3) / 4, r);            // QSTART
                for (m = 0; m < M; m = m + 1)
                    for (g = 0; g < 4; g = g + 1)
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
                npu_op(4, m, m % 16, r);
                if ($signed(r) !== sum) begin
                    if (errors < 10) $display("ERROR rowsum t=%0d m=%0d got %0d exp %0d", t, m, $signed(r), sum);
                    errors = errors + 1;
                end
            end
            $display("test %0d: M=%0d K=%0d N=%0d ones=%0d run=%0d cycles (ideal %0d)  errors=%0d",
                     t, M, K, N, ones, run_cycles, (M + ones) * Kw, errors);
        end
        // ================= VEC：逐元素運算 =================
        begin : vec_tests
            integer vt, n, Ha, Pa, Hb, Pb, kind, e, ia, ib, ta, tb2, sv, nw, aa, bb, vchk;
            reg signed [31:0] tab1 [0:255];
            reg signed [31:0] tab2 [0:255];
            reg signed [7:0]  av, bv, expv;
            vchk = 0;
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
                npu_op(1, aa, (Pa + 3) / 4, r);                 // A → X_mem
                npu_op(1, bb, ((Pb + 3) / 4) | 32'h80000000, r);  // B → B_mem
                npu_op(7, 0, 0, r);                             // START
                nw = (n + 3) / 4;
                for (e = 0; e < n; e = e + 1) begin
                    if (e % 4 == 0) begin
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
                    if ($signed(r[(e%4)*8 +: 8]) !== expv) begin
                        if (errors < 10) $display("ERROR VEC t=%0d kind=%0d e=%0d got %0d exp %0d", vt, kind, e,
                                                  $signed(r[(e%4)*8 +: 8]), expv);
                        errors = errors + 1;
                    end
                end
                npu_op(7, 2, 0, r);                             // STOP
                $display("vec test %0d: kind=%0d n=%0d Ha=%0d Pa=%0d Hb=%0d Pb=%0d last VEC read %0d cycles errors=%0d",
                         vt, kind, n, Ha, Pa, Hb, Pb, cyc, errors);
            end
            $display("VEC elements checked: %0d", vchk);
        end
        if (errors == 0) $display("ALL PASS"); else $display("FAILED: %0d errors", errors);
        $finish;
    end
endmodule
