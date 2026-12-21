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
    input idle_wr_en,
    input recomp_wr,
    input tag_eq,
    input mem_wr,
	input wr_vld,
	input wr_dty,
    input [3:0]mask, //
    input [18:0]tag_i,
    input [7:0]ni_index,
    input [7:0]index,
    input [7:0]index_hi,
    input [7:0]data_index,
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
    output vld_ni_o,
    output dty_o,
    output [18:0]tag_o,
    output [18:0]tag_ni_o
);
    // parameter definition //
    // wire write = cpu_wr | mem_wr;
    
    // instance struction //
    DualPortDistRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(8)
    ) vld_arr (
        .a(ni_index),
        .dpra(index),
        .d(vld_i),
        .clk(clk),
        .we(wr_vld),
        .spo(vld_ni_o),
        .dpo(vld_o)
    );
    
    DistributedRAM #(
        .DATA_WIDTH(1),
        .ADDR_WIDTH(8)
    ) dty_arr (
        .a(data_index),
        .d(dty_i),
        .clk(clk),
        .we(wr_dty),
        .spo(dty_o)
    );
    
    tag_block18b t_arr (.clk(clk), .write(mem_wr), .ni_index(ni_index), .index_lo(index), .index_hi(index_hi), .tag_i(tag_i), .tag_o(tag_o), .tag_ni_o(tag_ni_o));
    data_block32B d_arr (.clk(clk), .idle_wr_en(idle_wr_en), .recomp_wr(recomp_wr), .vld_o(vld_o), .tag_eq(tag_eq), .mem_wr(mem_wr), .mask(mask), .index(data_index), .word_offset(word_offset), .read_offset(read_offset), .data_sel_mem(data_sel_mem), .cpu_data_i(cpu_data_i), .mem_data_i(mem_data_i), .cpu_data_lo_o(cpu_data_lo_o), .cpu_data_hi_o(cpu_data_hi_o), .mem_data_o(mem_data_o));
    
    // input logic //
    
    
    // output logic //
    
endmodule