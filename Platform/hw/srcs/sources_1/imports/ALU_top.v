/* verilator lint_off UNUSEDSIGNAL */
`include "riscv_defs.v"
module ALU_top(
    input [3:0] ALU_ctrl,
    input [31:0] a,
    input [31:0] b,
    input        is_imm_i,
    output reg [31:0] out
);

// Single add/sub carry chain instead of computing (~b + 1) in a separate adder.
wire        is_sub   = (ALU_ctrl == `ALU_SUB);
wire [31:0] add_sub  = is_sub ? (a - b) : (a + b);
wire signed [31:0] a_signed = a;
wire [31:0] sll_out  = a << b[4:0];
wire [31:0] srl_out  = a >> b[4:0];
wire [31:0] sra_out  = a_signed >>> b[4:0];

always @(*) begin
    case (ALU_ctrl)
        `ALU_ADD,
        `ALU_SUB:              out = add_sub;
        `ALU_AND:              out = a & b;
        `ALU_OR:               out = a | b;
        `ALU_XOR:              out = a ^ b;
        `ALU_SHIFTL:           out = sll_out;
        `ALU_SHIFTR:           out = srl_out;
        `ALU_SHIFTR_ARITH:     out = sra_out;
        `ALU_LESS_THAN:        out = {31'b0, a < b};
        `ALU_LESS_THAN_SIGNED: out = {31'b0, $signed(a) < $signed(b)};
        default:               out = 32'b0;
    endcase
end

endmodule
