`timescale 1ns / 1ps
// Sequential instruction prefetcher (stream buffer) between icache_plus and
// icache_axiBus_bridge. Both sides use the bridge's native refill interface:
//   request : req_rm held with mem_addr until rm_rdy
//   response: rm_complete (one cycle) with rm_success and rm_data
//
// After a miss on line L it also reads L+1, L+2, ... (DEPTH lines at most) into
// a small buffer that the core never sees; a later miss on one of those lines
// is answered from the buffer. Only the refill latency changes: the I-cache
// still installs each line itself, exactly as if it had come from memory.
//
// fence.i (invalidate_i) empties the buffer, marks every prefetch in flight as
// stale and keeps the prefetcher idle until the next miss, which the front end
// holds back until the D-cache writeback walk has finished.
module icache_stream #(
    parameter PF_FIRST = 2,      // lines to prefetch after a miss outside the stream
    parameter PF_MORE  = 4       // ... once a prefetched line has been used (<= 4)
)(
    input              clk,
    input              rst_n,
    input              invalidate_i,

    // icache_plus side
    input              c_req_rm,
    input      [31:0]  c_mem_addr,
    output             c_rm_rdy,
    output reg         c_rm_complete,
    output reg         c_rm_success,
    output reg [255:0] c_rm_data,

    // icache_axiBus_bridge side
    output             b_req_rm,
    output     [31:0]  b_mem_addr,
    input              b_rm_rdy,
    input              b_rm_complete,
    input              b_rm_success,
    input      [255:0] b_rm_data
);
    localparam [2:0] S_IDLE = 3'd0,   // no miss being served
                     S_LOOK = 3'd1,   // is the missing line in the stream?
                     S_REQ  = 3'd2,   // issue the demand read
                     S_MEM  = 3'd3,   // wait for the demand read
                     S_BUF  = 3'd4;   // in the stream: wait until it has arrived, then return it
    reg [2:0]  st;
    reg [26:0] la;        // line being served
    reg        inv_seen;  // fence.i while serving it: do not start a stream from here

    // The stream: lines base .. base+n_req-1 requested, the first n_got arrived.
    reg [26:0] base;
    reg [2:0]  n_req, n_got, depth;
    reg        on;
    reg        base_ok;   // base .. base+3 stay inside the 128 MB of DDR
    wire       la_ok = ~(&la[21:2]);
    (* ram_style = "distributed" *) reg [255:0] buf_mem [0:3];   // indexed by line[1:0]

    // Reads in flight, oldest first (one AXI ID: responses come back in order).
    reg [5:0]  q_dem, q_stale;
    reg [2:0]  q_n;

    // Position of the missing line in the stream (registered at accept).
    wire [26:0] delta    = c_mem_addr[31:5] - base;
    reg         in_win;
    reg  [1:0]  pos;
    wire        in_strm = in_win & on & ({1'b0, pos} < n_req);

    assign c_rm_rdy = (st == S_IDLE);

    // ---- requests to the bridge (held in registers until accepted) ----
    reg         rq_v;
    reg  [26:0] rq_line;
    assign b_req_rm   = rq_v;
    assign b_mem_addr = {rq_line, 5'd0};
    wire        rq_acc = rq_v & b_rm_rdy;
    wire        rq_free = ~rq_v;

    // ---- responses ----
    wire rsp_dem   = b_rm_complete &  q_dem[0];
    wire rsp_pf    = b_rm_complete & ~q_dem[0] & ~q_stale[0];
    wire rsp_ok    = rsp_pf & b_rm_success & ~invalidate_i;
    wire rsp_err   = rsp_pf & ~b_rm_success;
    wire kill      = invalidate_i | rsp_err;    // drop the stream

    wire [1:0] wr_idx = base[1:0] + n_got[1:0];
    always @(posedge clk) if (rsp_pf) buf_mem[wr_idx] <= b_rm_data;

    // take the line at `pos` out of the stream
    wire take = (st == S_BUF) & on & ({1'b0, pos} < n_got) & ~kill;
    wire [255:0] buf_q = buf_mem[la[1:0]];

    // next prefetch: only when nothing more urgent needs the request register
    wire want_dem = (st == S_REQ);
    wire can_pf   = on & rq_free & ~want_dem & ~kill & ~take & (st != S_LOOK) &
                    (n_req < depth) & (q_n < 3'd5) & base_ok;
    wire [26:0] pf_line = base + {24'd0, n_req};

    // in-flight queue: pop on response, push when the request register is loaded
    wire        push     = (rq_free & want_dem) | can_pf;
    wire        push_dem = want_dem;
    wire [5:0]  dem_s    = b_rm_complete ? {1'b0, q_dem[5:1]}   : q_dem;
    wire [5:0]  stale_s  = b_rm_complete ? {1'b0, q_stale[5:1]} : q_stale;
    wire [2:0]  n_s      = q_n - {2'd0, b_rm_complete};
    wire [5:0]  slot     = 6'd1 << n_s;
    // a demand that misses the stream, and a kill, make all prefetches in flight stale
    wire        drop_all = kill | ((st == S_LOOK) & ~in_strm);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            q_dem <= 6'd0; q_stale <= 6'd0; q_n <= 3'd0;
        end else begin
            q_dem   <= push ? (push_dem ? (dem_s | slot) : (dem_s & ~slot)) : dem_s;
            q_stale <= drop_all ? 6'h3f : (push ? (stale_s & ~slot) : stale_s);
            q_n     <= n_s + {2'd0, push};
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rq_v <= 1'b0; rq_line <= 27'd0;
        end else if (rq_free) begin
            rq_v <= push; rq_line <= want_dem ? la : pf_line;
        end else if (rq_acc) begin
            rq_v <= 1'b0;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            st <= S_IDLE; la <= 27'd0; inv_seen <= 1'b0; in_win <= 1'b0; pos <= 2'd0;
            base <= 27'd0; n_req <= 3'd0; n_got <= 3'd0; depth <= 3'd0; on <= 1'b0; base_ok <= 1'b0;
            c_rm_complete <= 1'b0; c_rm_success <= 1'b0;
        end else begin
            c_rm_complete <= 1'b0;
            if (can_pf)  n_req <= n_req + 3'd1;
            if (rsp_ok)  n_got <= n_got + 3'd1;
            if (invalidate_i) inv_seen <= 1'b1;
            case (st)
                S_IDLE: begin
                    la     <= c_mem_addr[31:5];
                    in_win <= (delta[26:2] == 25'd0);
                    pos    <= delta[1:0];
                    inv_seen <= invalidate_i;
                    if (c_req_rm) st <= S_LOOK;
                end
                S_LOOK: st <= (in_strm & ~kill) ? S_BUF : S_REQ;
                S_REQ: if (rq_free) begin
                    st <= S_MEM;
                    if (~inv_seen & ~invalidate_i) begin   // the stream restarts behind this line
                        on <= 1'b1; base <= la + 27'd1; base_ok <= la_ok; n_req <= 3'd0; n_got <= 3'd0; depth <= PF_FIRST;
                    end
                end
                S_MEM: if (rsp_dem) begin
                    c_rm_complete <= 1'b1; c_rm_success <= b_rm_success;
                    st <= S_IDLE;
                end
                S_BUF: if (take) begin
                    c_rm_complete <= 1'b1; c_rm_success <= 1'b1;
                    base  <= la + 27'd1; base_ok <= la_ok;
                    n_req <= n_req - {1'b0, pos} - 3'd1;
                    n_got <= n_got - {1'b0, pos} - 3'd1 + {2'd0, rsp_ok};
                    depth <= PF_MORE;
                    st <= S_IDLE;
                end
                default: st <= S_IDLE;
            endcase
            if (drop_all) begin
                on <= 1'b0; n_req <= 3'd0; n_got <= 3'd0;
                if (st == S_BUF) st <= S_REQ;    // fence.i / bus error: read it from memory instead
            end
        end
    end

    always @(posedge clk) c_rm_data <= (st == S_MEM) ? b_rm_data : buf_q;
endmodule
