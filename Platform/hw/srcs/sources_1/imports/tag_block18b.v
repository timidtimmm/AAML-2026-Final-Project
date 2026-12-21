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
    input [7:0]index_q0,
    input [7:0]index_q1,
    input [7:0]index_q2,
    input [7:0]index_q3,
    input [18:0]tag_i,
    output [18:0]tag_o
);
    // Split 19-bit single-port tag RAM (256 sets) into 4 quarters so each index bus has fo <= 20.
    DistributedRAM #(
        .DATA_WIDTH(5),
        .ADDR_WIDTH(8)
    ) tag_arr_q0 (
        .a(index_q0),
        .d(tag_i[4:0]),
        .clk(clk),
        .we(write),
        .spo(tag_o[4:0])
    );

    DistributedRAM #(
        .DATA_WIDTH(5),
        .ADDR_WIDTH(8)
    ) tag_arr_q1 (
        .a(index_q1),
        .d(tag_i[9:5]),
        .clk(clk),
        .we(write),
        .spo(tag_o[9:5])
    );

    DistributedRAM #(
        .DATA_WIDTH(5),
        .ADDR_WIDTH(8)
    ) tag_arr_q2 (
        .a(index_q2),
        .d(tag_i[14:10]),
        .clk(clk),
        .we(write),
        .spo(tag_o[14:10])
    );

    DistributedRAM #(
        .DATA_WIDTH(4),
        .ADDR_WIDTH(8)
    ) tag_arr_q3 (
        .a(index_q3),
        .d(tag_i[18:15]),
        .clk(clk),
        .we(write),
        .spo(tag_o[18:15])
    );

endmodule
