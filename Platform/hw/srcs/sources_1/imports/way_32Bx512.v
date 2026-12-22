`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:55:42 PM
// Design Name: 
// Module Name: way_32Bx512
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



module way_32Bx512(
    input clk,
    input sb_wr,
    input [5:0] sb_idx,
    input [2:0] sb_wofs,
    input [3:0] sb_mask,
    input [31:0] sb_data,
    input recomp_wr,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [20:0]tag_i,
    input [5:0]index,
    input [5:0]index_hi,
    input [5:0]data_index,
    input [23:0]data_index_4,
    input [2:0]word_offset, // equal to the first three of 5 bits offset.
    input [2:0]read_offset,
    input data_sel_mem,
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
	input vld_i,
	input dty_i,
    
    output [31:0]cpu_data_lo_o,
    output [31:0]cpu_data_hi_o,
    output [255:0]mem_data_o,
    output vld_o,
    output dty_o,
    output [20:0]tag_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(6)
    ) vld_arr (
        .a(index_hi),
        .d(vld_i),
        .clk(clk),
        .we(wr_vld),
        .spo(vld_o)
    );
    
    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(6)
    ) dty_arr (
        .a(data_index),
        .d(dty_i),
        .clk(clk),
        .we(wr_dty),
        .spo(dty_o)
    );
    
    tag_block18b t_arr (.clk(clk), .write(mem_wr), .index_lo(index), .index_hi(index_hi), .tag_i(tag_i), .tag_o(tag_o));
    data_block32B d_arr (.clk(clk), .sb_wr(sb_wr), .sb_idx(sb_idx), .sb_wofs(sb_wofs), .sb_mask(sb_mask), .sb_data(sb_data), .recomp_wr(recomp_wr), .mem_wr(mem_wr), .mask(mask), .index_4(data_index_4), .word_offset(word_offset), .read_offset(read_offset), .data_sel_mem(data_sel_mem), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .cpu_data_lo_o(cpu_data_lo_o), .cpu_data_hi_o(cpu_data_hi_o), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule