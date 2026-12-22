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
    input sb_wr,
    input [5:0] sb_idx,
    input [2:0] sb_wofs,
    input [3:0] sb_mask,
    input [31:0] sb_data,
    input recomp_wr,
    input mem_wr,
    input [3:0]mask,
    input [23:0]index_4,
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

    // Posted store-hit buffer drives write-enable strictly from registered state (no tag_eq path).
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            wire        sb_bank_hit = sb_wr && (sb_wofs == j[2:0]);
            wire [3:0]  bank_we     = mem_wr ? 4'hf :
                                      sb_bank_hit ? sb_mask :
                                      (recomp_wr && word_ena[j]) ? mask : 4'b0000;
            wire [5:0]  bank_raddr  = index_4[(j/2)*6 +: 6];
            wire [5:0]  bank_waddr  = sb_wr ? sb_idx : bank_raddr;
            wire [31:0] bank_din    = data_sel_mem ? mem_data_i[j*32 + 31 -: 32] :
                                      sb_wr ? sb_data : cpu_data_i;
            wire [3:0]  bank_fwd    = (sb_bank_hit && (sb_idx == bank_raddr)) ? sb_mask : 4'b0000;
            SDPBRAMD #(
                .ADDR_WIDTH(6)
            ) b (
                .clk(clk),
                .mem_wr(mem_wr),
                .fwd_mask(bank_fwd),
                .we(bank_we),
                .waddr(bank_waddr),
                .din(bank_din),
                .raddr(bank_raddr),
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