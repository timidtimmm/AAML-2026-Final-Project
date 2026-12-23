/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    // The adder and the shifters are the slowest parts, so their results leave
    // separately and join in the last multiplexer (Backend_top.v, EX_result_r).
    output wire        is_add_o,   // ADD / SUB: the result is add_o
    output wire [31:0] add_o,
    output wire        is_slt_o,   // SLT / SLTU: the result is slt_o
    output wire        slt_o,
    output wire        is_shl_o,   // SLL
    output wire        is_shr_o,   // SRL / SRA
    input              shl_en_i,   // gated by the caller: sh_o is 0 unless one is set
    input              shr_en_i,
    output wire [31:0] sh_o,
    output reg  [31:0] out         // every other operation (0 for all of the above)
);

// Explicit single 32-bit adder/subtractor shared across ADD, SUB, SLT, and SLTU.
wire        is_sub    = (ALU_ctrl == `ALU_SUB) || (ALU_ctrl == `ALU_LESS_THAN) || (ALU_ctrl == `ALU_LESS_THAN_SIGNED);
wire [31:0] b_eff     = b ^ {32{is_sub}};
wire [31:0] add_sub   = a + b_eff + {31'd0, is_sub};
wire        sign_diff = a[31] ^ b[31];
assign is_add_o = (ALU_ctrl == `ALU_ADD) || (ALU_ctrl == `ALU_SUB);
assign add_o    = add_sub;
assign is_slt_o = (ALU_ctrl == `ALU_LESS_THAN) || (ALU_ctrl == `ALU_LESS_THAN_SIGNED);
assign slt_o    = sign_diff ? ((ALU_ctrl == `ALU_LESS_THAN) ? b[31] : a[31]) : add_sub[31];
// Explicit 3-stage barrel shifters (0..3 -> 0,4,8,12 -> 0,16) cut LUT depth and shamt fanout.
wire [31:0] sll_s0 = (b[1:0] == 2'd0) ? a :
                     (b[1:0] == 2'd1) ? {a[30:0], 1'b0} :
                     (b[1:0] == 2'd2) ? {a[29:0], 2'b0} :
                                        {a[28:0], 3'b0};
wire [31:0] sll_s1 = (b[3:2] == 2'd0) ? sll_s0 :
                     (b[3:2] == 2'd1) ? {sll_s0[27:0], 4'b0} :
                     (b[3:2] == 2'd2) ? {sll_s0[23:0], 8'b0} :
                                        {sll_s0[19:0], 12'b0};

wire        shr_fill = (ALU_ctrl == `ALU_SHIFTR_ARITH) & a[31];
wire [31:0] shr_s0 = (b[1:0] == 2'd0) ? a :
                     (b[1:0] == 2'd1) ? {shr_fill, a[31:1]} :
                     (b[1:0] == 2'd2) ? {{2{shr_fill}}, a[31:2]} :
                                        {{3{shr_fill}}, a[31:3]};
wire [31:0] shr_s1 = (b[3:2] == 2'd0) ? shr_s0 :
                     (b[3:2] == 2'd1) ? {{4{shr_fill}}, shr_s0[31:4]} :
                     (b[3:2] == 2'd2) ? {{8{shr_fill}}, shr_s0[31:8]} :
                                        {{12{shr_fill}}, shr_s0[31:12]};
assign is_shl_o = (ALU_ctrl == `ALU_SHIFTL);
assign is_shr_o = (ALU_ctrl == `ALU_SHIFTR) || (ALU_ctrl == `ALU_SHIFTR_ARITH);
assign sh_o = ({32{shl_en_i}} & (b[4] ? {sll_s1[15:0], 16'b0} : sll_s1)) |
              ({32{shr_en_i}} & (b[4] ? {{16{shr_fill}}, shr_s1[31:16]} : shr_s1));

always @(*) begin
    case (ALU_ctrl)
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        default:               out = 32'b0;
    endcase
end

endmodule
