module BranchUnit (
    input is_br,
    input is_j,
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output eq_o,
    output lt_o,
    output br_taken, // inst br taken
    output br_taken_pc
);
// 0 beq, 1 bne, 2 blt, 3 bge, 4 bltu, 5 bgeu
wire [31:0] u1 = reg_rd_data1;
wire [31:0] u2 = reg_rd_data2;
wire        eq = (u1 == u2);
wire [31:0] cmp_a = {u1[31] ^ ~cmp_op[2], u1[30:0]};
wire [31:0] cmp_b = {u2[31] ^ ~cmp_op[2], u2[30:0]};
wire        lt = (cmp_a < cmp_b);
(* dont_touch = "yes" *) wire br_taken_ctrl = ((cmp_op[2:1] == 2'b00) ? eq : lt) ^ cmp_op[0];
(* dont_touch = "yes" *) wire br_taken_pc_w = is_br & (((cmp_op[2:1] == 2'b00) ? eq : lt) ^ cmp_op[0]);
assign eq_o        = eq;
assign lt_o        = lt;
assign br_taken    = br_taken_ctrl;
assign br_taken_pc = br_taken_pc_w;

endmodule
