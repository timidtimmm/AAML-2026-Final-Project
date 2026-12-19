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
    parameter ADDR_WIDTH = 9
)(
    input wire clk,
    input wire [3:0] we,
    input wire [ADDR_WIDTH-1:0] waddr,
    input wire [31:0] din,
    input wire [ADDR_WIDTH-1:0] raddr,
    output reg [31:0] dout
);

    localparam DEPTH = 1 << ADDR_WIDTH;

    (* ram_style = "block" *)
    reg [31:0] ram [0:DEPTH-1];

    integer i;
    initial begin
        for (i = 0; i < DEPTH; i = i + 1) begin
            ram[i] = 0;
        end
    end

    // Single-port byte-write-enable WRITE_FIRST BRAM (waddr == raddr in data_block32B).
    wire [ADDR_WIDTH-1:0] addr = raddr;
    always @(posedge clk) begin
        if (we[0]) begin ram[addr][7:0]   <= din[7:0];   dout[7:0]   <= din[7:0];   end else dout[7:0]   <= ram[addr][7:0];
        if (we[1]) begin ram[addr][15:8]  <= din[15:8];  dout[15:8]  <= din[15:8];  end else dout[15:8]  <= ram[addr][15:8];
        if (we[2]) begin ram[addr][23:16] <= din[23:16]; dout[23:16] <= din[23:16]; end else dout[23:16] <= ram[addr][23:16];
        if (we[3]) begin ram[addr][31:24] <= din[31:24]; dout[31:24] <= din[31:24]; end else dout[31:24] <= ram[addr][31:24];
    end

endmodule