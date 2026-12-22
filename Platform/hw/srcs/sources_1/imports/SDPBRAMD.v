`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2026/01/06 15:15:13
// Design Name: 
// Module Name: SDPBRAMD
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


module SDPBRAMD #(
    parameter ADDR_WIDTH = 6
)(
    input wire clk,
    input wire mem_wr,
    input wire [3:0] we,
    input wire [ADDR_WIDTH-1:0] waddr,
    input wire [31:0] din,
    input wire [ADDR_WIDTH-1:0] raddr,
    output reg [31:0] dout
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "distributed" *) reg [7:0] ram0 [0:DEPTH-1];
    (* ram_style = "distributed" *) reg [7:0] ram1 [0:DEPTH-1];
    (* ram_style = "distributed" *) reg [7:0] ram2 [0:DEPTH-1];
    (* ram_style = "distributed" *) reg [7:0] ram3 [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram0[i] = 8'd0;
            ram1[i] = 8'd0;
            ram2[i] = 8'd0;
            ram3[i] = 8'd0;
        end
    end

    // Single-port byte-write-enable WRITE_FIRST distributed RAM (waddr == raddr in data_block32B).
    wire [ADDR_WIDTH-1:0] addr = raddr;
    always @(posedge clk) begin
        if (we[0]) ram0[addr] <= din[7:0];
        if (we[1]) ram1[addr] <= din[15:8];
        if (we[2]) ram2[addr] <= din[23:16];
        if (we[3]) ram3[addr] <= din[31:24];
        dout[7:0]   <= mem_wr ? din[7:0]   : ram0[addr];
        dout[15:8]  <= mem_wr ? din[15:8]  : ram1[addr];
        dout[23:16] <= mem_wr ? din[23:16] : ram2[addr];
        dout[31:24] <= mem_wr ? din[31:24] : ram3[addr];
    end

endmodule