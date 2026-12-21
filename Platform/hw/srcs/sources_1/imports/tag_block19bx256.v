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
    input [7:0]index,
    input [7:0]index_hi,
    input [18:0]tag_i,
    output [18:0]tag_o
);

    DistributedRAM #(
        .DATA_WIDTH(10),
        .ADDR_WIDTH(8)
    ) tag_arr_lo (
        .a(index),
        .d(tag_i[9:0]),
        .clk(clk),
        .we(write),
        .spo(tag_o[9:0])
    );

    DistributedRAM #(
        .DATA_WIDTH(9),
        .ADDR_WIDTH(8)
    ) tag_arr_hi (
        .a(index_hi),
        .d(tag_i[18:10]),
        .clk(clk),
        .we(write),
        .spo(tag_o[18:10])
    );

endmodule