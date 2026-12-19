`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:57:22 PM
// Design Name: 
// Module Name: data_block32B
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


module data_block32B(
    input clk,
    input idle_wr_en,
    input recomp_wr,
    input vld_o,
    input tag_eq,
    input mem_wr,
    input [3:0]mask,
    input [7:0]index,
    input [2:0]word_offset,
    input [2:0]read_offset,
    input data_sel_mem,
    input [31:0]cpu_data_i,
    input [255:0]mem_data_i,
    output [31:0]cpu_data_lo_o,
    output [31:0]cpu_data_hi_o,
    output [255:0]mem_data_o
    );
    
    // parameter definition //
    wire [7:0] word_ena = (8'd1 << word_offset);
    wire [31:0] word_o [0:7];

    // Keep tag_eq and BRAM write data selection decoupled for shallow write-enable LUTs.
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            (* dont_touch = "yes" *) wire [3:0] non_tag_we  = mem_wr ? 4'hf : ((recomp_wr && word_ena[j]) ? mask : 4'b0000);
            (* dont_touch = "yes" *) wire [3:0] idle_we_pre = (idle_wr_en && word_ena[j]) ? mask : 4'b0000;
            wire [3:0] bank_we     = non_tag_we | (idle_we_pre & {4{vld_o & tag_eq}});
            wire [31:0] bank_din   = data_sel_mem ? mem_data_i[j*32 + 31 -: 32] : cpu_data_i;
            SDPBRAMD #(
                .ADDR_WIDTH(8)
            ) b (
                .clk(clk), 
                .we(bank_we), 
                .waddr(index), 
                .din(bank_din), 
                .raddr(index), 
                .dout(word_o[j])
            );
        end
    endgenerate
    
    // Split 8-to-1 read mux into two explicit 4-to-1 LUT6 halves so dcache_pro merges read_offset[2] with way select.
    (* dont_touch = "yes" *) wire [31:0] cpu_lo4 =
        (read_offset[1:0] == 2'd0) ? word_o[0] :
        (read_offset[1:0] == 2'd1) ? word_o[1] :
        (read_offset[1:0] == 2'd2) ? word_o[2] : word_o[3];
    (* dont_touch = "yes" *) wire [31:0] cpu_hi4 =
        (read_offset[1:0] == 2'd0) ? word_o[4] :
        (read_offset[1:0] == 2'd1) ? word_o[5] :
        (read_offset[1:0] == 2'd2) ? word_o[6] : word_o[7];
    assign cpu_data_lo_o = cpu_lo4;
    assign cpu_data_hi_o = cpu_hi4;
    assign mem_data_o = {word_o[7],word_o[6],word_o[5],word_o[4],word_o[3],word_o[2],word_o[1],word_o[0]};
    
    
endmodule