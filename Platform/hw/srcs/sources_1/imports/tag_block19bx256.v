`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:42:07 PM
// Design Name: 
// Module Name: tag_block19bx256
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


module tag_block19bx256(
    input clk,
    input write,
    input [6:0]index,
    input [6:0]index_hi,
    input [19:0]tag_i,
    output [19:0]tag_o
);

    wire [9:0] tag_lo_spo, tag_hi_spo;
    reg  [19:0] tag_o_r;

    DistributedRAM #(
        .DATA_WIDTH(10),
        .ADDR_WIDTH(7)
    ) tag_arr_lo (
        .a(index),
        .d(tag_i[9:0]),
        .clk(clk),
        .we(write),
        .spo(tag_lo_spo)
    );

    DistributedRAM #(
        .DATA_WIDTH(10),
        .ADDR_WIDTH(7)
    ) tag_arr_hi (
        .a(index_hi),
        .d(tag_i[19:10]),
        .clk(clk),
        .we(write),
        .spo(tag_hi_spo)
    );

    always @(posedge clk) begin
        tag_o_r <= {tag_hi_spo, tag_lo_spo};
    end
    assign tag_o = tag_o_r;

endmodule