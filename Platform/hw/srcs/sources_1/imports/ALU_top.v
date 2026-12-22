/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out
);

// Explicit single 32-bit adder/subtractor shared across ADD, SUB, SLT, and SLTU.
wire        is_sub    = (ALU_ctrl == `ALU_SUB) || (ALU_ctrl == `ALU_LESS_THAN) || (ALU_ctrl == `ALU_LESS_THAN_SIGNED);
wire [31:0] b_eff     = b ^ {32{is_sub}};
wire [31:0] add_sub   = a + b_eff + {31'd0, is_sub};
wire        sign_diff = a[31] ^ b[31];
wire        ltu_out   = sign_diff ? b[31] : add_sub[31];
wire        lts_out   = sign_diff ? a[31] : add_sub[31];
wire [31:0]        sll_out = a << b[4:0];
// Unified 33-bit right shifter shared by SRL and SRA.
wire signed [32:0] shr_in  = {(ALU_ctrl == `ALU_SHIFTR_ARITH) & a[31], a};
wire signed [32:0] shr_33  = shr_in >>> b[4:0];
wire [31:0]        shr_out = shr_33[31:0];

always @(*) begin
    case (ALU_ctrl)
        `ALU_ADD,
        `ALU_SUB:              out = add_sub;
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        `ALU_SHIFTL:           out = sll_out;
        `ALU_SHIFTR,
        `ALU_SHIFTR_ARITH:     out = shr_out;
        `ALU_LESS_THAN:        out = {31'b0, ltu_out};
        `ALU_LESS_THAN_SIGNED: out = {31'b0, lts_out};
        default:               out = 32'b0;
    endcase
end

endmodule
