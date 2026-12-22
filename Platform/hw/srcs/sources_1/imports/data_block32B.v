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
    input vld_hit,
    input tag_eq,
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

    // Per-bank LUT6 hit-write enables keep fanout at fo=4 directly adjacent to each ram_bank.
    (* dont_touch = "yes" *) wire [7:0] idle_b_en = {
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd7),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd6),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd5),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd4),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd3),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd2),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd1),
        vld_hit & tag_eq & idle_wr_en & (word_offset == 3'd0)
    };

    // Keep tag_eq and BRAM write data selection decoupled for shallow write-enable LUTs.
    genvar j;
    generate
        for (j = 0; j < 8; j = j + 1) begin : ram_bank
            (* dont_touch = "yes" *) wire [3:0] non_tag_we = mem_wr ? 4'hf : ((recomp_wr && word_ena[j]) ? mask : 4'b0000);
            wire [3:0] bank_we    = non_tag_we | (mask & {4{idle_b_en[j]}});
            wire [31:0] bank_din   = data_sel_mem ? mem_data_i[j*32 + 31 -: 32] : cpu_data_i;
            wire [5:0] bank_idx    = index_4[(j/2)*6 +: 6];
            SDPBRAMD #(
                .ADDR_WIDTH(6)
            ) b (
                .clk(clk),
                .mem_wr(mem_wr),
                .we(bank_we), 
                .waddr(bank_idx), 
                .din(bank_din), 
                .raddr(bank_idx), 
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