module SRTDivider (
    input clk,
    input rst_n,
    input start,
    input wire [31:0] remainder,
    input wire [31:0] divisor,

    input wire [2:0] MUL_DIV_ctrl,

    output wire [31:0] DIV_out,
    output wire DIV_done
);
    localparam [1:0] S_IDLE = 2'd0, S_RUN = 2'd1, S_FIN = 2'd2;
    reg [1:0]  state;
    reg [5:0]  cnt;
    reg [31:0] orig_r, dv_r, q_r, acc_r;
    reg [31:0] res_r;
    reg        rem_r, d_zero_r, q_neg_r, r_neg_r, done_r;

    wire unsign   = MUL_DIV_ctrl[0];
    wire is_rem   = MUL_DIV_ctrl[1];
    wire r_sign   = remainder[31];
    wire d_sign   = divisor[31];
    wire [31:0] abs_r = (r_sign & ~unsign) ? -remainder : remainder;
    wire [31:0] abs_d = (d_sign & ~unsign) ? -divisor   : divisor;

    wire [32:0] rem_shift = {acc_r, q_r[31]};
    wire [32:0] rem_sub   = rem_shift - {1'b0, dv_r};
    wire        ge        = ~rem_sub[32];

    wire [31:0] q_final = d_zero_r ? 32'hFFFF_FFFF : (q_neg_r ? -q_r   : q_r);
    wire [31:0] r_final = d_zero_r ? orig_r        : (r_neg_r ? -acc_r : acc_r);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state    <= S_IDLE;
            cnt      <= 6'd0;
            orig_r   <= 32'd0;
            dv_r     <= 32'd0;
            q_r      <= 32'd0;
            acc_r    <= 32'd0;
            res_r    <= 32'd0;
            rem_r    <= 1'b0;
            d_zero_r <= 1'b0;
            q_neg_r  <= 1'b0;
            r_neg_r  <= 1'b0;
            done_r   <= 1'b0;
        end else begin
            done_r <= 1'b0;
            case (state)
                S_IDLE: if (start) begin
                    orig_r   <= remainder;
                    dv_r     <= abs_d;
                    q_r      <= abs_r;
                    acc_r    <= 32'd0;
                    rem_r    <= is_rem;
                    d_zero_r <= (divisor == 32'd0);
                    q_neg_r  <= (r_sign ^ d_sign) & ~unsign;
                    r_neg_r  <= r_sign & ~unsign;
                    cnt      <= 6'd32;
                    state    <= (divisor == 32'd0) ? S_FIN : S_RUN;
                end
                S_RUN: begin
                    acc_r <= ge ? rem_sub[31:0] : rem_shift[31:0];
                    q_r   <= {q_r[30:0], ge};
                    if (cnt == 6'd1) begin
                        state <= S_FIN;
                    end else begin
                        cnt <= cnt - 6'd1;
                    end
                end
                S_FIN: begin
                    res_r  <= rem_r ? r_final : q_final;
                    done_r <= 1'b1;
                    state  <= S_IDLE;
                end
                default: state <= S_IDLE;
            endcase
        end
    end

    assign DIV_out  = res_r;
    assign DIV_done = done_r;
endmodule
