module DSP_Multiplier (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        start,
    input  wire [31:0] multiplicand,
    input  wire [31:0] multiplier,
    input  wire [ 2:0] MUL_DIV_ctrl,

    output      [31:0] MUL_out,
    output reg         MUL_done
);

    localparam MUL    = 3'b000;
    localparam MULH   = 3'b001;
    localparam MULHSU = 3'b010;
    localparam MULHU  = 3'b011;

    wire unsigned_a = (MUL_DIV_ctrl == MULHU);
    wire unsigned_b = (MUL_DIV_ctrl == MULHU) || (MUL_DIV_ctrl == MULHSU);

    wire signed [32:0] a = {unsigned_a ? 1'b0 : multiplicand[31], multiplicand};
    wire signed [32:0] b = {unsigned_b ? 1'b0 : multiplier[31],   multiplier};

    // 5-stage parallel partial-product pipeline (4 single DSP48E1s with MREG/PREG packing, zero cascade).
    // Stage 1: register sign/zero-extended operands to decouple EX forwarding.
    reg signed [32:0] a_r, b_r;
    reg               high_r, high_r2, high_r3, high_r4, high;
    reg               mul_v1, mul_v2, mul_v3, mul_v4;

    wire signed [17:0] a_lo = {1'b0, a_r[16:0]};
    wire signed [15:0] a_hi = a_r[32:17];
    wire signed [17:0] b_lo = {1'b0, b_r[16:0]};
    wire signed [15:0] b_hi = b_r[32:17];

    // Stages 2-3: 4 independent single-DSP multiplies + output reg (no reset for DSP MREG/PREG packing).
    (* use_dsp = "yes" *) reg signed [35:0] m00, m00_p;
    (* use_dsp = "yes" *) reg signed [33:0] m01, m01_p;
    (* use_dsp = "yes" *) reg signed [33:0] m10, m10_p;
    (* use_dsp = "yes" *) reg signed [31:0] m11, m11_p;

    // Stage 4: fabric partial-product sum pairs.
    reg        [16:0] lo17_r, lo17_out;
    (* use_dsp = "no" *) reg signed [35:0] s0;
    (* use_dsp = "no" *) reg signed [48:0] s1;

    // Stage 5: final sum (held stable until next multiply finishes).
    (* use_dsp = "no" *) reg signed [48:0] hi49;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mul_v1   <= 1'b0;
            mul_v2   <= 1'b0;
            mul_v3   <= 1'b0;
            mul_v4   <= 1'b0;
            MUL_done <= 1'b0;
        end else begin
            mul_v1   <= start;
            mul_v2   <= mul_v1;
            mul_v3   <= mul_v2;
            mul_v4   <= mul_v3;
            MUL_done <= mul_v4;
        end
    end

    always @(posedge clk) begin
        if (start) begin
            a_r    <= a;
            b_r    <= b;
            high_r <= (MUL_DIV_ctrl != MUL);
        end
        m00     <= a_lo * b_lo;
        m01     <= a_lo * b_hi;
        m10     <= a_hi * b_lo;
        m11     <= a_hi * b_hi;
        high_r2 <= high_r;

        m00_p   <= m00;
        m01_p   <= m01;
        m10_p   <= m10;
        m11_p   <= m11;
        high_r3 <= high_r2;

        lo17_r  <= m00_p[16:0];
        s0      <= $signed({19'd0, m00_p[33:17]}) + $signed({{2{m01_p[33]}}, m01_p});
        s1      <= $signed({{15{m10_p[33]}}, m10_p}) + $signed({m11_p, 17'd0});
        high_r4 <= high_r3;

        if (mul_v4) begin
            hi49     <= $signed({{13{s0[35]}}, s0}) + s1;
            lo17_out <= lo17_r;
            high     <= high_r4;
        end
    end

    wire [65:0] prod66 = {hi49, lo17_out};
    assign MUL_out = high ? prod66[63:32] : prod66[31:0];

endmodule
