`timescale 1ns / 1ps
//////////////////////////////////////////////////////////////////////////////////
// Company: 
// Engineer: 
// 
// Create Date: 2025/11/07 00:36:46
// Design Name: 
// Module Name: dcache_pro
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


module dcache_pro(
    input clk,
    input rst_n,
    
	// cpu interface //
	input [31:0] cpu_daddr_i,
	input [31:0] cpu_fast_daddr_i,
	input cpu_fast_sel_i,
    input [31:0]cpu_data_i,
    input [3:0]mask_i,
    input cpu_req_wr,
    input cpu_req_rd,
	output reg [31:0]cpu_data_o,
    output dcache_rdy_o,
	output reg dcache_data_vld_o,
	output reg [1:0]d_exception,
	output hit_o, // combinational hit/miss for this cycle's request -- for the future MEM stage's hit=no-stall/miss=stall logic
	
	// MMU interface
	input invalidate_i,
	input flush_i,
	input writeback_i,
	input zero_i,            // cbo.zero: the whole line becomes 0 (dirty), without reading memory
	input clean_all_i,       // fence.i: write back every dirty line and invalidate all (level, held until clean_done_o)
	output clean_done_o,     // one-cycle pulse when the whole-cache writeback walk has finished
	
	// mem interface //
	output reg [31:0] mem_addr,
	// AR, R
    input rm_rdy,
	input [255:0]rm_data,
	input rm_success,
	input rm_complete,
	output reg rm_vld,
	
	// AW, W
	input wm_rdy,
    output reg [255:0]wm_data,
    output reg wm_vld,
    
    //B
    input wm_success,
    input wm_complete 
);  
    
    // cpu valid
	
	// way parameter //
	wire [20:0] tag_0, tag_1;
    reg [1:0]mem_wr;  
	reg [1:0]wr_vld;
	reg [1:0]wr_dty_non_idle;
	reg vld_i;
	reg dty_i;
	wire dty_0,dty_1;
    reg [20:0]cache_tag_i;
    reg [2:0]cache_ofs_i; 
	reg [3:0]cache_mask;
    reg [31:0]cache_cpu_data_i;
    reg [255:0]cache_mem_data_i;
    wire [20:0]tag_i;
    wire [5:0]idx_i;
    wire [2:0]word_ofs_i;
    reg exception_laf;
    reg exception_saf;
    
    
    wire [31:0]cpu_data_lo0,cpu_data_hi0,cpu_data_lo1,cpu_data_hi1;
    wire [255:0]mem_data_o1,mem_data_o0;
	
	// hold signal //
	reg hold_cpu_wr;
    reg [20:0]hold_tag_i;
    reg [5:0]hold_idx_i;
    reg [2:0]hold_word_ofs;
    reg [31:0]hold_data_i;
    reg [3:0]hold_mask;
    reg hold_match0;
    reg hold_match1;
    reg hold_lru;
    reg hold_wb;
	reg hold_flush;
	reg hold_zero;
	reg [20:0]hold_tag0;
	reg [20:0]hold_tag1;
	
	// decode address (slow and fast selected directly inside per-way index muxes)
	wire [20:0] tag_slow, tag_fast;
	wire [5:0]  idx_slow, idx_fast;
	wire [2:0]  wofs_slow, wofs_fast;
	assign {tag_slow, idx_slow, wofs_slow} = cpu_daddr_i[31:2];
	assign {tag_fast, idx_fast, wofs_fast} = cpu_fast_daddr_i[31:2];
	assign tag_i      = cpu_fast_sel_i ? tag_fast  : tag_slow;
	assign idx_i      = cpu_fast_sel_i ? idx_fast  : idx_slow;
	assign word_ofs_i = cpu_fast_sel_i ? wofs_fast : wofs_slow;
	
    // replacement related parameter  //
    wire lru;
    wire is_dty = lru ? dty_1 : dty_0;

    // hit_miss & replacement policy //
    (* max_fanout = 8 *) reg data_o_sel;
	wire vld_0,vld_1;
    // Explicit 3-bit chunk LUT6 equality eliminates CARRY4 chains on the critical hit_o path.
    (* dont_touch = "yes" *) wire [6:0] eq0_g = {
        (tag_i[20:18] == tag_0[20:18]), (tag_i[17:15] == tag_0[17:15]),
        (tag_i[14:12] == tag_0[14:12]), (tag_i[11: 9] == tag_0[11: 9]),
        (tag_i[ 8: 6] == tag_0[ 8: 6]), (tag_i[ 5: 3] == tag_0[ 5: 3]),
        (tag_i[ 2: 0] == tag_0[ 2: 0])
    };
    (* dont_touch = "yes" *) wire [6:0] eq1_g = {
        (tag_i[20:18] == tag_1[20:18]), (tag_i[17:15] == tag_1[17:15]),
        (tag_i[14:12] == tag_1[14:12]), (tag_i[11: 9] == tag_1[11: 9]),
        (tag_i[ 8: 6] == tag_1[ 8: 6]), (tag_i[ 5: 3] == tag_1[ 5: 3]),
        (tag_i[ 2: 0] == tag_1[ 2: 0])
    };
    (* dont_touch = "yes" *) wire eq0_lo = &eq0_g[3:0];
    (* dont_touch = "yes" *) wire eq0_hi = vld_0 & (&eq0_g[6:4]);
    (* dont_touch = "yes" *) wire eq1_lo = &eq1_g[3:0];
    (* dont_touch = "yes" *) wire eq1_hi = vld_1 & (&eq1_g[6:4]);
    (* dont_touch = "yes" *) wire match1 = eq1_lo & eq1_hi;
    (* dont_touch = "yes" *) wire match0 = eq0_lo & eq0_hi;
	wire match = match0 | match1;
	wire comp_mode = cpu_req_rd | cpu_req_wr;
    wire hit =  comp_mode & match;
    assign hit_o = match;
	
    
    // FSM parameter //
    parameter IDLE = 0;//000   
	parameter WM = 1;  //001    // 
	parameter WMEND = 2;//010
	parameter RM = 3;   //011
	parameter RMEND = 4;//100
	parameter EXC = 5;  //101
	parameter RECOMP = 6;//110  // Recompare when miss
	parameter CL_SCAN = 7;      // fence.i walk: look for a dirty way at walk_idx, invalidate the set once clean
	parameter CL_WM = 8;        // fence.i walk: write that line to memory
	parameter CL_WMEND = 9;     // fence.i walk: wait for the write response, then clear dirty
	parameter CL_DONE = 10;     // fence.i walk: every set clean and invalid
	parameter ZFILL = 11;       // cbo.zero miss: install a zero line in the LRU way (after writing back a dirty victim)

    reg [3:0]cs, ns;
	parameter DRAIN = 12;       // CMO done, waiting for posted writes to finish
	parameter INVAL = 13;       // cbo.inval / clean cbo.flush: clear valid/dirty next cycle

	// ---- posted write-backs (AAML final project) ----------------------------
	// A dirty victim evicted by a miss (or by cbo.zero) is handed to the bridge
	// and the refill starts right away instead of first waiting for the write
	// response; up to WB_MAX writes may be outstanding. The interconnect
	// returns write responses in order (single ID), so a counter and a FIFO
	// of their line addresses track them. Ordering rules:
	//   * a refill of a line that still has a write outstanding waits for it;
	//   * cbo.clean / cbo.flush / cbo.inval and the fence.i walk complete only
	//     once every outstanding write has its response, so anything that
	//     reads DDR after them (the NPU, the I-cache) sees all earlier stores.
	// WB_POST = 0 gives the old behaviour (every write waits for its response).
	parameter WB_POST = 1;
	localparam WB_MAX = 8;
	reg  [3:0]  wb_cnt;
	reg         wb_zero, wb_one;       // wb_cnt == 0 / == 1, registered with it (they feed the CPU's stall logic)
	wire [3:0]  wb_cnt_next;
	reg  [2:0]  wb_head, wb_tail;
	reg  [7:0]  wb_valid;
	reg  [26:0] wb_line [0:7];
	wire        wb_ok   = (wb_cnt < WB_MAX);
	wire        w_issue = wm_vld;             // wm_vld is only raised with wm_rdy
	wire        w_done  = wm_complete;
	wire [26:0] rd_line = {hold_tag_i, hold_idx_i};
	// Pre-registered hazard flag breaks the 8x27-bit compare out of FSM_onehot_cs/rm_vld.
	// Omit combinational w_issue: an evicted dirty victim in WM can never match the missed rd_line,
	// breaking the dcache_axiBus_bridge -> rd_hazard path.
	wire [26:0] hz_tgt  = (cs == IDLE) ? {tag_i, idx_i} : rd_line;
	reg         rd_hazard;
	reg         hz_any;
	integer     hz;
	always @(*) begin
		hz_any = 1'b0;
		for (hz = 0; hz < 8; hz = hz + 1) begin : hz_chk
			reg v;
			v = wb_valid[hz] & ~(w_done && (wb_head == hz[2:0]));
			if (v && (wb_line[hz] == hz_tgt)) hz_any = 1'b1;
		end
	end
	wire posted = WB_POST && !(hold_wb | hold_flush);   // a miss / cbo.zero victim
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			wb_cnt    <= 0;
			wb_zero   <= 1'b1;
			wb_one    <= 1'b0;
			wb_head   <= 0;
			wb_tail   <= 0;
			wb_valid  <= 8'd0;
			rd_hazard <= 1'b0;
		end
		else begin
			if(w_issue)begin
				wb_line[wb_tail] <= mem_addr[31:5];
				wb_tail <= wb_tail + 1'b1;
			end
			if(w_done)
				wb_head <= wb_head + 1'b1;
			case ({w_issue, w_done})
				2'b10: wb_valid <= wb_valid | (8'd1 << wb_tail);
				2'b01: wb_valid <= wb_valid & ~(8'd1 << wb_head);
				2'b11: wb_valid <= (wb_valid & ~(8'd1 << wb_head)) | (8'd1 << wb_tail);
				default: ;
			endcase
			wb_cnt    <= wb_cnt_next;
			wb_zero   <= (wb_cnt_next == 4'd0);
			wb_one    <= (wb_cnt_next == 4'd1);
			rd_hazard <= hz_any;
		end
	end

	// fence.i whole-cache writeback walk state
	reg [5:0]walk_idx;
	(* max_fanout = 8, equivalent_register_removal = "no" *) reg [5:0] non_idle_idx_w0, non_idle_idx_w0_hi, non_idle_idx_w1, non_idle_idx_w1_hi, non_idle_idx_d;
	reg walk_way;
	reg [20:0]walk_tag;
	wire walk_dty0 = vld_0 & dty_0;
	wire walk_dty1 = vld_1 & dty_1;
	assign clean_done_o = (cs == CL_DONE) && wb_zero;
	assign wb_cnt_next  = wb_cnt + {3'b0, w_issue} - {3'b0, w_done};

	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			walk_idx <= 0;
			non_idle_idx_w0    <= 6'd0;
			non_idle_idx_w0_hi <= 6'd0;
			non_idle_idx_w1    <= 6'd0;
			non_idle_idx_w1_hi <= 6'd0;
			non_idle_idx_d     <= 6'd0;
			walk_way <= 0;
			walk_tag <= 0;
		end
		else if(cs == IDLE)begin
			walk_idx <= 0;
			non_idle_idx_w0    <= clean_all_i ? 6'd0 : idx_i;
			non_idle_idx_w0_hi <= clean_all_i ? 6'd0 : idx_i;
			non_idle_idx_w1    <= clean_all_i ? 6'd0 : idx_i;
			non_idle_idx_w1_hi <= clean_all_i ? 6'd0 : idx_i;
			non_idle_idx_d     <= clean_all_i ? 6'd0 : idx_i;
		end
		else if(cs == CL_SCAN)begin
			if(walk_dty0 | walk_dty1)begin
				walk_way <= ~walk_dty0;
				walk_tag <= walk_dty0 ? tag_0 : tag_1;
			end
			else begin
				walk_idx <= walk_idx + 1;
				non_idle_idx_w0    <= walk_idx + 6'd1;
				non_idle_idx_w0_hi <= walk_idx + 6'd1;
				non_idle_idx_w1    <= walk_idx + 6'd1;
				non_idle_idx_w1_hi <= walk_idx + 6'd1;
				non_idle_idx_d     <= walk_idx + 6'd1;
			end
		end
	end
    //reg skip_wb;
	
	// signal hold //
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)begin
			hold_tag0        <= 0;
			hold_tag1        <= 0;
			hold_cpu_wr      <= 0;
			hold_tag_i       <= 0;
			hold_idx_i       <= 0;
			hold_word_ofs	 <= 0;
			hold_data_i      <= 0;
			hold_flush       <= 0;
			hold_wb          <= 0;
			hold_zero        <= 0;
			hold_mask        <= 0;
			hold_match0      <= 0;
            hold_match1      <= 0;
            hold_lru         <= 0;end
		else if(cs == IDLE)begin 
			hold_tag0        <= tag_0;
			hold_tag1        <= tag_1;
			hold_cpu_wr      <=  cpu_req_wr;
            hold_tag_i       <=  tag_i;
            hold_idx_i       <=  idx_i;
            hold_word_ofs    <=  word_ofs_i;
            hold_data_i      <=  cpu_data_i;
			hold_flush       <=  flush_i;
            hold_wb          <=  writeback_i;
            hold_zero        <=  zero_i;
            hold_mask        <=  mask_i; 
            hold_match0      <= match0;
            hold_match1      <= match1;
            hold_lru         <= lru;end
    end
    
    // state control //
    (* max_fanout = 8 *) reg cs_is_idle, cs_is_recomp;
    (* equivalent_register_removal = "no" *) reg cs_is_idle_w0, cs_is_idle_w0_hi, cs_is_idle_w1, cs_is_idle_w1_hi, cs_is_idle_d;
    wire wb_empty = wb_zero;
    wire cmo_fw   = flush_i | writeback_i;
    wire cmo_any  = clean_all_i | cmo_fw | zero_i | invalidate_i;
    wire idle_cmo_ok = ~clean_all_i & wb_empty & writeback_i & ~flush_i &
                       ~(match1 & dty_1) & ~(match0 & dty_0);
    wire idle_hit_local = ~cmo_fw & ~zero_i & ~invalidate_i & comp_mode & (match0 | match1);

    reg non_idle_to_idle;
    always @(*) begin
        case (cs)
            WM, RM, CL_SCAN, CL_WM, CL_WMEND: non_idle_to_idle = 1'b0;
            WMEND:   non_idle_to_idle = wm_complete & wb_one & ((hold_wb | hold_flush) | ~wm_success);
            RMEND:   non_idle_to_idle = rm_complete & ~rm_success;
            CL_DONE: non_idle_to_idle = wb_empty;
            DRAIN:   non_idle_to_idle = wb_empty;
            INVAL:   non_idle_to_idle = wb_empty;
            default: non_idle_to_idle = 1'b1;
        endcase
    end

    // Flatten ns_is_idle_direct so late match1/match0 enter only the final LUT6.
    wire idle_stay_base = ~cmo_any & ~comp_mode;
    wire idle_stay_hit  = ~cmo_any & comp_mode;
    wire idle_wb_pre    = ~clean_all_i & wb_empty & writeback_i & ~flush_i;
    wire ni_stay        = ~cs_is_idle & non_idle_to_idle;
    (* keep = "true" *) wire ns_idle_m00 = ni_stay | (cs_is_idle & (idle_stay_base | idle_wb_pre));
    (* keep = "true" *) wire ns_idle_m01 = ni_stay | (cs_is_idle & (idle_stay_base | idle_stay_hit | (idle_wb_pre & ~dty_0)));
    (* keep = "true" *) wire ns_idle_m10 = ni_stay | (cs_is_idle & (idle_stay_base | idle_stay_hit | (idle_wb_pre & ~dty_1)));
    (* keep = "true" *) wire ns_idle_m11 = ni_stay | (cs_is_idle & (idle_stay_base | idle_stay_hit | (idle_wb_pre & ~dty_0 & ~dty_1)));
    wire ns_is_idle_direct =
        match1 ? (match0 ? ns_idle_m11 : ns_idle_m10)
               : (match0 ? ns_idle_m01 : ns_idle_m00);
    wire ns_is_recomp_direct = (cs == RMEND) & rm_complete & rm_success;

    wire non_idle_data_vld = ((cs == WMEND) & wm_complete & wb_one & wm_success & (hold_wb | hold_flush)) |
                             ((cs == DRAIN) & wb_empty) | ((cs == INVAL) & wb_empty) | (cs == ZFILL) | cs_is_recomp;
    wire data_vld = cs_is_idle ? (idle_cmo_ok | idle_hit_local) : non_idle_data_vld;
    wire do_lru   = (cs_is_idle & idle_hit_local) | (cs == ZFILL) | cs_is_recomp;

    always@(posedge clk or negedge rst_n)begin //state update
        if(!rst_n) begin
            cs           <= IDLE;
            cs_is_idle       <= 1'b1;
            cs_is_idle_w0    <= 1'b1;
            cs_is_idle_w0_hi <= 1'b1;
            cs_is_idle_w1    <= 1'b1;
            cs_is_idle_w1_hi <= 1'b1;
            cs_is_idle_d     <= 1'b1;
            cs_is_recomp     <= 1'b0;
        end else begin
            cs               <= ns;
            cs_is_idle       <= ns_is_idle_direct;
            cs_is_idle_w0    <= ns_is_idle_direct;
            cs_is_idle_w0_hi <= ns_is_idle_direct;
            cs_is_idle_w1    <= ns_is_idle_direct;
            cs_is_idle_w1_hi <= ns_is_idle_direct;
            cs_is_idle_d     <= ns_is_idle_direct;
            cs_is_recomp     <= ns_is_recomp_direct;
        end
    end

    wire idle_wr_en = cs_is_idle & cpu_req_wr & ~(flush_i | writeback_i | zero_i | invalidate_i);
    // 1-entry posted store-hit buffer decouples RAM write-enable from IDLE tag compare.
    reg        sb_vld;
    reg        sb_way;
    reg [5:0]  sb_idx;
    reg [2:0]  sb_wofs;
    reg [3:0]  sb_mask;
    reg [31:0] sb_data;
    wire       sb_cap = idle_wr_en & match;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sb_vld  <= 1'b0;
            sb_way  <= 1'b0;
            sb_idx  <= 6'd0;
            sb_wofs <= 3'd0;
            sb_mask <= 4'd0;
            sb_data <= 32'd0;
        end else begin
            // Only looked at in the cycle after sb_cap (sb_vld = 1), so the
            // payload is captured every cycle: no enable from the tag compare.
            sb_vld  <= sb_cap;
            sb_way  <= match1;
            sb_idx  <= idx_i;
            sb_wofs <= word_ofs_i;
            sb_mask <= mask_i;
            sb_data <= cpu_data_i;
        end
    end
    wire sb_wr0 = sb_vld & ~sb_way;
    wire sb_wr1 = sb_vld &  sb_way;
    wire recomp_wr0 = cs_is_recomp & hold_cpu_wr & ~hold_lru;
    wire recomp_wr1 = cs_is_recomp & hold_cpu_wr &  hold_lru;
    wire [1:0] cpu_wr = {(idle_wr_en & match1) | recomp_wr1,
                         (idle_wr_en & match0) | recomp_wr0};
    (* dont_touch = "yes" *) wire       idle_dty_en_k = cs_is_idle & ~(flush_i | writeback_i | zero_i | invalidate_i) & cpu_req_wr;
    (* dont_touch = "yes" *) wire [1:0] wr_dty_ni_k   = wr_dty_non_idle;
    wire [1:0] wr_dty = {wr_dty_ni_k[1] | (idle_dty_en_k & match1),
                         wr_dty_ni_k[0] | (idle_dty_en_k & match0)};
    
	// state transfer //
    always@(*)begin
        ns = IDLE;
		case(cs)
			IDLE :  if(clean_all_i)
						ns = CL_SCAN;
					else if(flush_i | writeback_i)begin
						ns = (match1 & dty_1 | match0 & dty_0) ? WM : (flush_i ? INVAL : (!wb_zero ? DRAIN : IDLE));
					end
					else if(zero_i)
						ns = (match | ~is_dty) ? ZFILL : WM;
					else if(invalidate_i)
						ns = INVAL;
					else if(hit | !comp_mode ) begin
						ns = IDLE;
					end
					else if(is_dty)
						ns = WM;
					else
						ns = RM;
			WM : 	if(wm_rdy & wb_ok)
						ns = posted ? (hold_zero ? ZFILL : RM) : WMEND;
					else
						ns = WM;
			// waits for the response of its own write, the youngest one
			WMEND: 	if(wm_complete & wb_one & wm_success)begin //update cache block&status
						ns = (hold_wb | hold_flush) ? IDLE : (hold_zero ? ZFILL : RM);
					end
				    else if(wm_complete & wb_one & ~wm_success)
				        ns = IDLE;
					else
						ns = WMEND;
			RM : 	if(rm_rdy & ~rd_hazard)
						ns = RMEND;
					else
						ns = RM;
			RMEND : if(rm_complete)begin
						ns = rm_success ? RECOMP : IDLE;
					end
					else 
						ns = RMEND;
			RECOMP: begin
			            ns = IDLE;
			        end               
			CL_SCAN:if(walk_dty0 | walk_dty1)
						ns = CL_WM;
					else if(walk_idx == 6'd63)
						ns = CL_DONE;
					else
						ns = CL_SCAN;
			// posted: the line is with the bridge, so it is clean; CL_DONE waits
			// for every outstanding response. Rescan the same set (other way).
			CL_WM : if(wm_rdy & wb_ok)
						ns = WB_POST ? CL_SCAN : CL_WMEND;
					else
						ns = CL_WM;
			CL_WMEND: if(wm_complete)   // rescan the same set: the other way may be dirty too
						ns = CL_SCAN;
					else
						ns = CL_WMEND;
			CL_DONE: ns = wb_zero ? IDLE : CL_DONE;
			DRAIN  : ns = wb_zero ? IDLE : DRAIN;
			ZFILL  : ns = IDLE;
			INVAL  : ns = !wb_zero ? DRAIN : IDLE;
			default:ns = IDLE;
		endcase
	end

    always@(*)begin
        vld_i = 0;
        wr_vld = 2'b00;
        dty_i = 0;
        wr_dty_non_idle = 2'b00;
        mem_wr = 2'b00;
        {exception_saf,exception_laf} = 0;
		case(cs)
			IDLE :  if(flush_i | writeback_i)begin
						// Clean flush clears vld/dty in INVAL so IDLE tag compare never drives vld_arr/WE.
					end
					else if(zero_i) begin
						// Zero-fill executes in ZFILL on the next cycle to keep mem_wr off the tag-match path.
					end
					else if(invalidate_i) begin
						// Invalidate clears vld/dty in INVAL on the next cycle to keep tag compare off vld_arr/WE.
					end
					// else if(writeback_i) begin
						// ns = (match1 & dty_1 | match0 & dty_0) ? WM : IDLE;
					// end
					else begin
						// wr_dty in IDLE is already gated by (vld & tag_eq), so skip hit here
						// to keep the tag-compare path off dty_arr/I.
						dty_i = cpu_req_wr;
					end
			// posted: the victim's data is with the bridge now, so it is clean
			WM :    if(wm_rdy & wb_ok & posted)
						wr_dty_non_idle = {hold_lru, ~hold_lru};
			WMEND: 	if(wm_complete & wb_one & wm_success)begin //update cache block&status
						wr_dty_non_idle = (hold_wb | hold_flush) ? {hold_match1, hold_match0} : {hold_lru, ~hold_lru};//lru ? 2'b10 : 2'b01;
						wr_vld = {hold_match1 & hold_flush, hold_match0 & hold_flush};
						//dty_i = 0;
					end
				    else if(wm_complete & wb_one & ~wm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			RMEND : if(rm_complete & rm_success)begin
					    mem_wr = {hold_lru, ~hold_lru};//lru ? 2'b10 : 2'b01;
						wr_dty_non_idle = mem_wr;
						wr_vld = mem_wr;
						vld_i = 1;
					end
				    else if(rm_complete & ~rm_success)
				        {exception_saf,exception_laf} = {hold_cpu_wr,~hold_cpu_wr};
			// fence.i walk: this set is clean (or was just written back), so drop
			// both ways. After the walk the D-cache is empty, and software can hand
			// any buffer to the NPU's AXI writeback without one cbo.inval per line.
			// (The dirty bits are already 0 here: a line is only ever dirty while valid.)
			CL_SCAN: if(!(walk_dty0 | walk_dty1))
						wr_vld = 2'b11;             // vld_i = 0
			CL_WM : if(wm_rdy & wb_ok & WB_POST)
						wr_dty_non_idle = {walk_way, ~walk_way};
			CL_WMEND: if(wm_complete)   // clear dirty even on a failed write, so the walk always terminates
						wr_dty_non_idle = {walk_way, ~walk_way};
			ZFILL : begin               // zero-fill hit (hold_match*) or miss (LRU way)
						mem_wr = (hold_match0 | hold_match1) ? {hold_match1, hold_match0} : {hold_lru, ~hold_lru};
						wr_vld = mem_wr;
						vld_i  = 1;
						wr_dty_non_idle = mem_wr;
						dty_i  = 1;
					end
			INVAL : begin
						wr_vld          = {hold_match1, hold_match0};
						wr_dty_non_idle = {hold_match1, hold_match0};
					end
			RECOMP: begin
                        //cpu_wr = {(hold_tag_i == tag_1) & hold_cpu_wr, (hold_tag_i == tag_0) & hold_cpu_wr};
                        dty_i  = hold_cpu_wr;
                        wr_dty_non_idle = {recomp_wr1, recomp_wr0};
			        end            
		endcase
	end
	
	always@(posedge clk or negedge rst_n)begin
	   if(!rst_n)begin
            d_exception <= 0;
	   end
	   else begin
	       d_exception <= {exception_saf,exception_laf};
	   end
	end

    
	// Define cache input
	always@(*)begin
		if(cs == IDLE)begin
			cache_tag_i = tag_i;
			cache_ofs_i = word_ofs_i;
			cache_mask = mask_i;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = cpu_data_i;end
		else if(cs == WM)begin //RO cache, tag & data
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == WMEND)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RM)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mem_data_i = rm_data;
			cache_mask = 0;
			cache_cpu_data_i = 0;end
		else if(cs == RMEND)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
		else if(cs == CL_SCAN || cs == CL_WM || cs == CL_WMEND)begin
			cache_tag_i = walk_tag;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end
		else if(cs == ZFILL)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = 256'd0;
			cache_cpu_data_i = 0;end
		else if(cs == RECOMP)begin
			cache_tag_i = hold_tag_i;
			cache_ofs_i = hold_word_ofs;
			cache_mask = hold_mask;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = hold_data_i;end
		else begin
			cache_tag_i = 0;
			cache_ofs_i = 0;
			cache_mask = 0;
			cache_mem_data_i = rm_data;
			cache_cpu_data_i = 0;end	
	end
	
	
	// WM/RM setting
	always@(*)begin
       rm_vld = 0;
       wm_vld = 0;
       wm_data = 0;
       mem_addr = 0;
	   if(cs == WM)begin
	       wm_vld = wm_rdy & wb_ok;
			if(hold_flush | hold_wb)begin
			   wm_data = hold_match1 ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_match1 ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_match1 ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
			else begin
			   wm_data = hold_lru ? mem_data_o1 : mem_data_o0;
			   //mem_addr = {hold_lru ? tag_1 : tag_0, hold_idx_i,5'd0};
			   mem_addr = {hold_lru ? hold_tag1 : hold_tag0, hold_idx_i,5'd0};
			end
	   end
	   else if(cs == CL_WM)begin
	       wm_vld = wm_rdy & wb_ok;
	       wm_data = walk_way ? mem_data_o1 : mem_data_o0;
	       mem_addr = {walk_tag, walk_idx, 5'd0};
	   end
	   else if(cs == RM)begin
	       rm_vld = ~rd_hazard;
	       mem_addr = {hold_tag_i,hold_idx_i,5'd0};
	   end
    end

	// output logic
    assign dcache_rdy_o = (cs == IDLE);
    
    (* max_fanout = 8 *) reg [2:0] read_ofs_r;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            data_o_sel <= 1'b0;
            read_ofs_r <= 3'd0;
        end else begin
            data_o_sel <= cs_is_recomp ? hold_lru : match1;
            read_ofs_r <= cs_is_recomp ? hold_word_ofs : word_ofs_i;
        end
    end

    // Merge way select and read_ofs_r[2] into one explicit 4-to-1 LUT6 mux.
    (* dont_touch = "yes" *) wire [31:0] cpu_data_mux =
        data_o_sel ? (read_ofs_r[2] ? cpu_data_hi1 : cpu_data_lo1)
                   : (read_ofs_r[2] ? cpu_data_hi0 : cpu_data_lo0);
    always @(*) begin
        cpu_data_o = cpu_data_mux;
    end
	
	always@(posedge clk or negedge rst_n)begin
		if(!rst_n)
			dcache_data_vld_o <= 0;
		else
			dcache_data_vld_o <= data_vld; 
	end
    

    
    // instance construction //
    wire data_sel_mem = (cs == RMEND) | (cs == ZFILL);
    // Per-quarter LUT5 index muxes keep each single-port RAM256X1S index bus at fo <= 20.
    // Per-half LUT5 index muxes keep each 64-set RAM64X1S index bus at fo <= 11.
    wire [5:0] cache_idx_w0    = cs_is_idle_w0    ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_w0;
    wire [5:0] cache_idx_w0_hi = cs_is_idle_w0_hi ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_w0_hi;
    wire [5:0] cache_idx_w1    = cs_is_idle_w1    ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_w1;
    wire [5:0] cache_idx_w1_hi = cs_is_idle_w1_hi ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_w1_hi;
    wire [5:0] cache_idx_d     = cs_is_idle_d     ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d0_0 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d0_1 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d0_2 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d0_3 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d1_0 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d1_1 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d1_2 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;
    (* dont_touch = "yes" *) wire [5:0] cache_idx_d1_3 = cs_is_idle_d ? (cpu_fast_sel_i ? idx_fast : idx_slow) : non_idle_idx_d;

    lru_1b lru_arr(clk, do_lru, cache_idx_d, lru);
	
    way_32Bx512 way0(
        .clk(clk),
        .sb_wr(sb_wr0),
        .sb_idx(sb_idx),
        .sb_wofs(sb_wofs),
        .sb_mask(sb_mask),
        .sb_data(sb_data),
        .recomp_wr(recomp_wr0),
        .mem_wr(mem_wr[0]),
		.wr_vld(wr_vld[0]),
		.wr_dty(wr_dty[0]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_w0),
        .index_hi(cache_idx_w0_hi),
        .data_index(cache_idx_d),
        .data_index_4({cache_idx_d0_3, cache_idx_d0_2, cache_idx_d0_1, cache_idx_d0_0}),
        .word_offset(cache_ofs_i),
        .read_offset(read_ofs_r),
        .data_sel_mem(data_sel_mem),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_lo_o(cpu_data_lo0),
        .cpu_data_hi_o(cpu_data_hi0),
        .mem_data_o(mem_data_o0),
        .vld_o(vld_0),
        .dty_o(dty_0),
        .tag_o(tag_0)
    );
    
    way_32Bx512 way1(
        .clk(clk),
        .sb_wr(sb_wr1),
        .sb_idx(sb_idx),
        .sb_wofs(sb_wofs),
        .sb_mask(sb_mask),
        .sb_data(sb_data),
        .recomp_wr(recomp_wr1),
        .mem_wr(mem_wr[1]),
		.wr_vld(wr_vld[1]),
		.wr_dty(wr_dty[1]),
		.vld_i(vld_i),
		.dty_i(dty_i),
        .mask(cache_mask),
        .tag_i(cache_tag_i),
        .index(cache_idx_w1),
        .index_hi(cache_idx_w1_hi),
        .data_index(cache_idx_d),
        .data_index_4({cache_idx_d1_3, cache_idx_d1_2, cache_idx_d1_1, cache_idx_d1_0}),
        .word_offset(cache_ofs_i),
        .read_offset(read_ofs_r),
        .data_sel_mem(data_sel_mem),
        .cpu_data_i(cache_cpu_data_i),
        .mem_data_i(cache_mem_data_i),
        .cpu_data_lo_o(cpu_data_lo1),
        .cpu_data_hi_o(cpu_data_hi1),
        .mem_data_o(mem_data_o1),
        .vld_o(vld_1),
        .dty_o(dty_1),
        .tag_o(tag_1)
    );
endmodule
