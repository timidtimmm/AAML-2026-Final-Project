`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 02/09/2026 08:41:09 PM
// Design Name: 
// Module Name: vld_block1bx256
// Project Name: 
// Target Devices: 
// Tool Versions: 
// Description: 
// 
//////////////////////////////////////////////////////////////////////////////////

module vld_block1bx256(
    input clk,
    input rst_n,       
    input invalidate, 
    input write,
    input vld_i,
    input [6:0] index,
    output vld_o
);
    
    reg [127:0] valid_array;
    reg vld_r;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            valid_array <= 128'b0;
            vld_r       <= 1'b0;
        end else if (invalidate) begin
            valid_array <= 128'b0;
            vld_r       <= 1'b0;
        end else begin
            if (write) valid_array[index] <= vld_i;
            vld_r <= write ? vld_i : valid_array[index];
        end
    end

    assign vld_o = vld_r;

endmodule