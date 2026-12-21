`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:56:36 PM
// Design Name: 
// Module Name: tag_block18b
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


module tag_block18b(
    input clk,
    input write,
    input [5:0]index_lo,
    input [5:0]index_hi,
    input [20:0]tag_i,
    output [20:0]tag_o
);
    // 64-set (ADDR_WIDTH=6) single-RAMS64E tag RAM split into 11+10 bits (fo <= 11, no MUXF7/MUXF8).
    DistributedRAM #(
        .DATA_WIDTH(11),
        .ADDR_WIDTH(6)
    ) tag_arr_lo (
        .a(index_lo),
        .d(tag_i[10:0]),
        .clk(clk),
        .we(write),
        .spo(tag_o[10:0])
    );

    DistributedRAM #(
        .DATA_WIDTH(10),
        .ADDR_WIDTH(6)
    ) tag_arr_hi (
        .a(index_hi),
        .d(tag_i[20:11]),
        .clk(clk),
        .we(write),
        .spo(tag_o[20:11])
    );

endmodule
