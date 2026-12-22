`timescale 1ns / 1ps
module icache_plus(
    input clk, 
	input rst_n, 
	input fetch_vld, 
	input [31:0] fetch_addr,
    input invalidate_i, 
	input flush_i, 
	output flush_status_o,
    output icache_rdy_o, 
	output reg [31:0] cpu_inst_o,
    output reg i_exception, 
	output hit_o, 
	output reg icache_vld_o,
    input rm_rdy, 
	output reg [31:0] mem_addr, 
	input rm_success,
    input rm_complete, 
	output reg req_rm, 
	input [255:0] rm_data
);
    reg fifo_en; wire fifo; reg wr0, wr1; reg [255:0] mem_data;
    wire [31:0] cpu_inst_0, cpu_inst_1;
    wire [19:0] cache_tag; wire [6:0] cache_idx; wire [4:0] cache_ofs;
    wire [19:0] tag_i; wire [6:0] idx_i; wire [4:0] ofs_i;
    assign {tag_i, idx_i, ofs_i} = fetch_addr;
    
    reg [7:0] sram_working_idx;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) sram_working_idx <= 8'hFF;
        else sram_working_idx <= {1'b0, cache_idx};
    end
    wire sram_ready = ({1'b0, idx_i} == sram_working_idx);

    wire [19:0] tag_0, tag_1; wire vld_0, vld_1;
    (* dont_touch = "yes" *) wire vld1_k = vld_1;
    (* dont_touch = "yes" *) wire vld0_k = vld_0;
    wire tag_eq1 = (tag_i == tag_1);
    wire tag_eq0 = (tag_i == tag_0);
    wire match1  = vld1_k & tag_eq1;
    (* dont_touch = "yes" *) wire hit      = ((vld1_k & tag_eq1) | (vld0_k & tag_eq0)) & sram_ready;
    (* dont_touch = "yes" *) wire hit_idle = ((vld1_k & tag_eq1) | (vld0_k & tag_eq0)) & sram_ready & cs[0];
    assign hit_o = hit_idle;
    
    reg invld_s, flush_s;
    assign flush_status_o = flush_s;
    
    // Explicit one-hot encoding keeps flush_i to a single final LUT into cs.
    localparam [3:0] IDLE = 4'b0001, RM = 4'b0010, UPDATE = 4'b0100, RECOMP = 4'b1000;
    (* fsm_encoding = "none" *) reg [3:0] cs;
    (* equivalent_register_removal = "no" *) reg cs0_w0_lo, cs0_w0_hi, cs0_w1_lo, cs0_w1_hi, cs0_v0, cs0_v1;
    (* dont_touch = "yes" *) wire idle_miss_nf = cs[0] & fetch_vld & sram_ready & ~hit & ~invalidate_i;
    (* dont_touch = "yes" *) wire next_cs0_nf  = (cs[0] & ~idle_miss_nf) | (cs[2] & rm_complete & ~rm_success) | cs[3];
    (* dont_touch = "yes" *) wire cs1_stay     = cs[1] & ~rm_rdy;
    (* dont_touch = "yes" *) wire idle_hit_nf  = cs[0] & fetch_vld & sram_ready & hit & ~invalidate_i;
    wire start_rm    = idle_miss_nf & ~flush_i;
    wire idle_hit_ok = idle_hit_nf  & ~flush_i;
    wire next_cs0    = next_cs0_nf  | (cs[0] & flush_i);
    wire next_cs1    = (idle_miss_nf & ~flush_i) | cs1_stay;

    assign icache_rdy_o = cs[0] && (!fetch_vld || hit || invalidate_i);

    assign cache_tag = cs[0] ? tag_i : mem_addr[31:12];
    wire [6:0] cache_idx_w0_lo = cs0_w0_lo ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_w0_hi = cs0_w0_hi ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_w1_lo = cs0_w1_lo ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_w1_hi = cs0_w1_hi ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_v0    = cs0_v0    ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_v1    = cs0_v1    ? idx_i : mem_addr[11:5];
    wire [6:0] cache_idx_d     = cs[0]     ? idx_i : mem_addr[11:5];
    assign cache_idx = cache_idx_d;
    assign cache_ofs = cs[0] ? ofs_i : mem_addr[4:0];
    
    reg wr_vld0, wr_vld1, vld_i;
    
    always @(posedge clk or negedge rst_n) begin
        if(!rst_n) begin
            cs <= IDLE;
            cs0_w0_lo <= 1'b1; cs0_w0_hi <= 1'b1;
            cs0_w1_lo <= 1'b1; cs0_w1_hi <= 1'b1;
            cs0_v0 <= 1'b1; cs0_v1 <= 1'b1;
            req_rm <= 0; fifo_en <= 0;
            {wr_vld1, wr_vld0} <= 2'b00; vld_i <= 0; i_exception <= 0;
            mem_addr <= 0; icache_vld_o <= 0; invld_s <= 0; flush_s <= 0;
            cpu_inst_o <= 32'h00000013; // NOP
        end else begin
            cs[0] <= next_cs0;
            cs0_w0_lo <= next_cs0; cs0_w0_hi <= next_cs0;
            cs0_w1_lo <= next_cs0; cs0_w1_hi <= next_cs0;
            cs0_v0 <= next_cs0; cs0_v1 <= next_cs0;
            cs[1] <= next_cs1;
            cs[2] <= (cs[1] &  rm_rdy)   | (cs[2] & ~rm_complete);
            cs[3] <= (cs[2] &  rm_complete & rm_success);
            case(cs)
                IDLE : begin
                    vld_i <= 0; i_exception <= 0; fifo_en <= 0;
                    invld_s <= 0; flush_s <= 0; mem_addr <= {tag_i, idx_i, ofs_i};
                    cpu_inst_o <= match1 ? cpu_inst_1 : cpu_inst_0;
                    {wr_vld1, wr_vld0} <= 2'b00;
                    icache_vld_o <= idle_hit_ok;
                    if (start_rm) begin
                        req_rm <= 1'b1;
                    end
                end
                RM : begin
                    invld_s <= invld_s | invalidate_i; flush_s <= flush_s | flush_i;
                    if(rm_rdy) begin req_rm <= 0; end
                end
                UPDATE : begin
                    invld_s <= invld_s | invalidate_i; flush_s <= flush_s | flush_i;
                    if(rm_complete & rm_success) begin
                        fifo_en <= 1;
                        vld_i <= (!invld_s) & (!invalidate_i);
                        {wr_vld1, wr_vld0} <= fifo ? 2'b10 : 2'b01;
                    end else if(rm_complete & ~rm_success) begin
                        i_exception <= 1;
                    end
                end
                RECOMP : begin 
                    fifo_en <= 0; {wr_vld1, wr_vld0} <= 2'b00;
                    icache_vld_o <= 0; 
                end
            endcase
        end
    end
    
    always @(*) begin
        {wr1, wr0} = 0; mem_data = 0;
        if(cs[2] && rm_complete && rm_success) begin
            {wr1, wr0} = fifo ? 2'b10 : 2'b01; mem_data = rm_data;
        end
    end
    
    // fifo is only read in UPDATE (cs[2]) and written in RECOMP (cs[3]); mem_addr holds the line index there.
    fifo_block1bx256 f0(.clk(clk), .en(fifo_en), .index(mem_addr[11:5]), .fifo(fifo));    
    way_32Bx256 w0(.clk(clk), .rst_n(rst_n), .invalidate(invalidate_i), .write(wr0), .wr_vld(wr_vld0), .tag_i(cache_tag), .index(cache_idx_w0_lo), .index_hi(cache_idx_w0_hi), .vld_index(cache_idx_v0), .data_index(cache_idx_d), .word_offset(cache_ofs[4:2]), .mem_data(mem_data), .vld_i(vld_i), .tag_o(tag_0), .cpu_inst_o(cpu_inst_0), .vld_o(vld_0));
    way_32Bx256 w1(.clk(clk), .rst_n(rst_n), .invalidate(invalidate_i), .write(wr1), .wr_vld(wr_vld1), .tag_i(cache_tag), .index(cache_idx_w1_lo), .index_hi(cache_idx_w1_hi), .vld_index(cache_idx_v1), .data_index(cache_idx_d), .word_offset(cache_ofs[4:2]), .mem_data(mem_data), .vld_i(vld_i), .tag_o(tag_1), .cpu_inst_o(cpu_inst_1), .vld_o(vld_1));
endmodule