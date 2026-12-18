module Inst_buf(
    input clk,
    input rst_n,
    
    input         push_valid_i,
    input [31:0]  push_pc_i,
    input [31:0]  push_inst_i,
    input         push_pred_taken_i,
    output        push_ready_o,
    output        almost_full_o, 
    
    input         flush,
    
    output        inst_rdy_o,
    output [31:0] inst_pc_o,
    output [31:0] inst_o,
    output        inst_pred_taken_o,
    input         req_inst_i
);
	localparam FIFO_DEPTH = 16;
    wire is_full, is_empty;
    wire [4:0] buf_count;
    wire [64:0] buf_dout;

    assign almost_full_o = (buf_count >= FIFO_DEPTH - 2);
    assign inst_rdy_o    = ~is_empty;
    assign push_ready_o  = ~is_full;
    assign {inst_pred_taken_o, inst_pc_o, inst_o} = buf_dout;

    // Pack PC, instruction, and prediction into a single queue to cut pop/flush fanout.
    IB_queue #(
        .DATASIZE(65),
        .DEPTH(FIFO_DEPTH)
    ) m_ib_queue (
        .clk_i    (clk),
        .rst_n    (rst_n),
        .data_i   ({push_pred_taken_i, push_pc_i, push_inst_i}),
        .push_i   (push_valid_i),
        .pop_i    (req_inst_i),
        .flush_i  (flush),
        .count_o  (buf_count),
        .is_full  (is_full),
        .is_empty (is_empty),
        .data_o   (buf_dout)
    );

endmodule
