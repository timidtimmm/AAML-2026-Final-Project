`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:54:52 PM
// Design Name: 
// Module Name: lru_1b
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
// Dependencies: 
// 
// Revision:
// Revision 0.01 - File Created
// Additional Comments:
// 
//////////////////////////////////////////////////////////////////////////////////


module lru_1b(
    input clk,
    input hit,
    input [8:0]index,
    output lru
);
    (* ram_style = "distributed" *)
    reg ram [0:511];

    reg       wr_en_r;
    reg [8:0] wr_idx_r;
    reg       wr_val_r;

    integer i;
    initial begin
        for (i = 0; i < 512; i = i + 1) begin
            ram[i] = 1'b0;
        end
        wr_en_r  = 1'b0;
        wr_idx_r = 9'd0;
        wr_val_r = 1'b0;
    end

    wire ram_rd = ram[index];
    assign lru  = (wr_en_r && (wr_idx_r == index)) ? wr_val_r : ram_rd;

    // Keep RAM write in its own always block so Vivado infers SDP distributed RAM.
    always @(posedge clk) begin
        if (wr_en_r) begin
            ram[wr_idx_r] <= wr_val_r;
        end
    end

    always @(posedge clk) begin
        wr_en_r  <= hit;
        wr_idx_r <= index;
        wr_val_r <= ~lru;
    end
endmodule
