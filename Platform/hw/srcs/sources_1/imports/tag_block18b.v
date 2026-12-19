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
    input [8:0]index_lo,
    input [8:0]index_hi,
    input [17:0]tag_i,
    output [17:0]tag_o
);
    // Split 18-bit tag RAM into two 9-bit halves so RAMS64E address fanout drops by 2x.
    DistributedRAM #(
        .DATA_WIDTH(9),
        .ADDR_WIDTH(9)
    ) tag_arr_lo (
        .a(index_lo),
        .d(tag_i[8:0]),
        .clk(clk),
        .we(write),
        .spo(tag_o[8:0])
    );

    DistributedRAM #(
        .DATA_WIDTH(9),
        .ADDR_WIDTH(9)
    ) tag_arr_hi (
        .a(index_hi),
        .d(tag_i[17:9]),
        .clk(clk),
        .we(write),
        .spo(tag_o[17:9])
    );

endmodule
