module MUL_DIV_top (
    input clk,
    input rst_n,

    input [31:0] data1,
    input [31:0] data2,

    input MUL_DIV_start,
    input [2:0] MUL_DIV_ctrl,

    output [31:0] MUL_DIV_out,
    output        MUL_done_o,
    output        DIV_done_o
);

    wire is_MUL = ~MUL_DIV_ctrl[2];
    wire is_DIV =  MUL_DIV_ctrl[2];
    wire MUL_done, DIV_done;
    wire [31:0] MUL_out, DIV_out;

    // Which unit the in-flight operation belongs to.
    //
    // The old output mux was
    //     MUL_done ? MUL_out : DIV_done ? DIV_out : 0
    // which collapsed to zero the moment *_done deasserted. That is why
    // Backend_top.v needed EX_hold_MUL_DIV to snapshot the value. Latching the
    // selector at dispatch instead keeps MUL_out -- the DSP's own output
    // register -- readable for as long as the MEM slot holds the multiply.
    //
    // DIV_out still has to be snapshotted: SRTDivider's stages are clocked
    // unconditionally (DIV_Reg.v wires every en to 1'b1), so its result is
    // valid only on the cycle DIV_done is high.
    reg sel_div;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)             sel_div <= 1'b0;
        else if (MUL_DIV_start) sel_div <= is_DIV;
    end

    // Register DIV_out and DIV_done by 1 cycle to break the SRTDivider path to EX/MEM.
    reg [31:0] DIV_out_r;
    reg        DIV_done_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            DIV_out_r  <= 32'd0;
            DIV_done_r <= 1'b0;
        end else begin
            DIV_done_r <= DIV_done;
            if (DIV_done) DIV_out_r <= DIV_out;
        end
    end

    assign MUL_DIV_out = sel_div ? DIV_out_r : MUL_out;
    assign MUL_done_o  = MUL_done;
    assign DIV_done_o  = DIV_done_r;

    DSP_Multiplier m_DSP_Multiplier(
        .clk(clk),
        .rst_n(rst_n),
        .start(MUL_DIV_start & is_MUL),
        .multiplicand(data1),
        .multiplier(data2),

        .MUL_DIV_ctrl(MUL_DIV_ctrl),

        .MUL_out(MUL_out),
        .MUL_done(MUL_done)
    );

    // Register divider inputs by 1 cycle to decouple forwarding from SRTDivider normalization.
    reg        div_start_r;
    reg [31:0] div_data1_r, div_data2_r;
    reg [2:0]  div_ctrl_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            div_start_r <= 1'b0;
            div_data1_r <= 32'd0;
            div_data2_r <= 32'd0;
            div_ctrl_r  <= 3'd0;
        end else begin
            div_start_r <= MUL_DIV_start & is_DIV;
            if (MUL_DIV_start & is_DIV) begin
                div_data1_r <= data1;
                div_data2_r <= data2;
                div_ctrl_r  <= MUL_DIV_ctrl;
            end
        end
    end

    SRTDivider m_SRTDivider(
        .clk(clk),
        .rst_n(rst_n),
        .start(div_start_r),
        .remainder(div_data1_r),
        .divisor(div_data2_r),

        .MUL_DIV_ctrl(div_ctrl_r),

        .DIV_out(DIV_out),
        .DIV_done(DIV_done)
    );

endmodule
