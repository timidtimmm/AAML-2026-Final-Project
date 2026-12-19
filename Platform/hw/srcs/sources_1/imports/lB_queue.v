//-----------------------------------------------------------------
// IB Queue
//-----------------------------------------------------------------

module IB_queue
#(
    parameter DATASIZE = 32,
    parameter DEPTH = 16,
    parameter CNT_WIDTH = $clog2(DEPTH+1)
)  
(
    input clk_i,
    input rst_n,
    input [DATASIZE-1:0] data_i,
    input push_i,
    input pop_i,
	input flush_i,
	
    output [CNT_WIDTH-1:0] count_o,
	output is_full,
	output is_empty,
    output [DATASIZE-1:0] data_o
);

localparam ADDRSIZE = 32;

// Storage has 2 * DEPTH entries while at most DEPTH are valid. When the queue
// is full, wr_ptr is DEPTH entries ahead of rd_ptr, so a write never hits a
// valid entry. The array write enable is then just push_i: it does not depend
// on flush_i or pop_i (both come from the late branch redirect).
localparam SLOTS = 2 * DEPTH;
reg [DATASIZE-1:0] ram_q[SLOTS-1:0];

localparam PTR_WIDTH = $clog2(SLOTS);
reg [PTR_WIDTH-1:0] wr_ptr;
(* extract_enable = "no" *) reg [PTR_WIDTH-1:0] rd_ptr;
(* extract_enable = "no" *) reg [CNT_WIDTH-1:0] count;
(* extract_enable = "no" *) reg empty_r;

wire empty   = empty_r;
wire full    = (count == DEPTH);
wire accept  = ~full;
wire valid   = ~empty_r;
wire push_ok = accept && push_i;
wire pop_ok  = (~empty_r) && pop_i;

assign data_o = ram_q[rd_ptr];
assign is_full = full;
assign is_empty = empty;
assign count_o = count;

// Pre-compute next count/rd_ptr off early signals so late pop_i only drives one final mux LUT.
(* dont_touch = "yes" *) wire [CNT_WIDTH-1:0] count_if_nopop = flush_i ? {CNT_WIDTH{1'b0}} : (push_ok ? (count + 1'b1) : count);
(* dont_touch = "yes" *) wire [CNT_WIDTH-1:0] count_if_pop   = flush_i ? {CNT_WIDTH{1'b0}} : (push_ok ? count : (count - 1'b1));
(* dont_touch = "yes" *) wire [PTR_WIDTH-1:0] rd_ptr_next_p1 = rd_ptr + 1'b1;

always @(posedge clk_i or negedge rst_n) begin
    if (~rst_n) begin
        wr_ptr  <= 0;
        rd_ptr  <= 0;
        count   <= 0;
        empty_r <= 1'b1;
    end else begin
        if (flush_i) wr_ptr <= 0;
        else if (push_ok) wr_ptr <= wr_ptr + 1'b1;

        rd_ptr  <= flush_i ? {PTR_WIDTH{1'b0}} : (pop_ok ? rd_ptr_next_p1 : rd_ptr);
        count   <= pop_ok ? count_if_pop : count_if_nopop;
        empty_r <= flush_i ? 1'b1 : (pop_ok ? (push_ok ? 1'b0 : (count == 1)) : (push_ok ? 1'b0 : empty_r));
    end
end

// Entries outside the valid window are never read as valid data.
always @(posedge clk_i) begin
    if (push_i) ram_q[wr_ptr] <= data_i;
end

endmodule
