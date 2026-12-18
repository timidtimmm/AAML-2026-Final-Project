module BranchUnit (
    input is_br,
    input is_j,
    
    input [2:0] cmp_op,
    input signed [31:0] reg_rd_data1,
    input signed [31:0] reg_rd_data2,

    output br_taken // inst br taken
);
// 0 beq, 1 bne, 2 blt, 3 bge, 4 bltu, 5 bgeu
wire [31:0] u1 = reg_rd_data1;
wire [31:0] u2 = reg_rd_data2;
wire eq      = (u1 == u2);
wire u_lt    = (u1 < u2);
wire s_lt    = (u1[31] ^ u2[31]) ? u1[31] : u_lt;
wire cmp_raw = (cmp_op[2:1] == 2'b00) ? eq : (cmp_op[2] ? u_lt : s_lt);
wire valid_op = (cmp_op[2:1] != 2'b11);

assign br_taken = valid_op & ((is_br & (cmp_raw ^ cmp_op[0])) | is_j);

endmodule
