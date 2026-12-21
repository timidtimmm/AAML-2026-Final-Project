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
    input [7:0]ni_index,
    input [7:0]index_lo,
    input [7:0]index_hi,
    input [18:0]tag_i,
    output [18:0]tag_o,
    output [18:0]tag_ni_o
);
    // Dual-port distributed RAM: Port A serves non-IDLE writes/CL_SCAN, Port B reads live CPU index.
    DualPortDistRAM #(
        .DATA_WIDTH(10),
        .ADDR_WIDTH(8)
    ) tag_arr_lo (
        .a(ni_index),
        .dpra(index_lo),
        .d(tag_i[9:0]),
        .clk(clk),
        .we(write),
        .spo(tag_ni_o[9:0]),
        .dpo(tag_o[9:0])
    );

    DualPortDistRAM #(
        .DATA_WIDTH(9),
        .ADDR_WIDTH(8)
    ) tag_arr_hi (
        .a(ni_index),
        .dpra(index_hi),
        .d(tag_i[18:10]),
        .clk(clk),
        .we(write),
        .spo(tag_ni_o[18:10]),
        .dpo(tag_o[18:10])
    );

endmodule
