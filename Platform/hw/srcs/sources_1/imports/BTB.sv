`timescale 1ns / 1ps

// Direct-mapped Branch Target Buffer with per-entry direction prediction.
//
// lookup_pc_i is read combinationally.  When the indexed entry is valid and
// its tag matches, lookup_hit_o is asserted and lookup_target_o contains the
// previously recorded branch target. Conditional-branch entries also carry
// an independent 2-bit saturating counter. Direct jumps are always predicted
// taken after allocation and do not use the counter.
//
// The resolve stage should assert update_en_i for a branch or jump whose
// target is known. JALR must remain excluded because its target is dynamic.
module BTB #(
    // ENTRY_NUM must be a power of two and at least two.
    parameter integer ENTRY_NUM = 32
) (
    input  logic        clk,
    input  logic        rst_n,

    // Fetch/lookup interface
    input  logic [31:0] lookup_pc_i,
    output logic        lookup_hit_o,
    output logic        lookup_predict_taken_o,
    output logic        lookup_is_jump_o,
    output logic [31:0] lookup_target_o,

    // Branch resolution/update interface
    input  logic        update_en_i,
    input  logic [31:0] update_pc_i,
    input  logic [31:0] update_target_i,
    input  logic        update_is_jump_i,
    input  logic        update_taken_i
);

localparam integer INDEX_WIDTH = $clog2(ENTRY_NUM);
localparam integer TAG_WIDTH   = 32 - INDEX_WIDTH - 2;

localparam logic [1:0] STRONGLY_NOT_TAKEN = 2'b00;
localparam logic [1:0] WEAKLY_NOT_TAKEN   = 2'b01;
localparam logic [1:0] WEAKLY_TAKEN       = 2'b10;
localparam logic [1:0] STRONGLY_TAKEN     = 2'b11;

logic                              valid_array  [0:ENTRY_NUM-1];
logic                              is_jump_array[0:ENTRY_NUM-1];
(* ram_style = "distributed" *) logic [TAG_WIDTH-1:0] tag_array    [0:ENTRY_NUM-1];
(* ram_style = "distributed" *) logic [31:0]          target_array [0:ENTRY_NUM-1];
logic [1:0]                        counter_array[0:ENTRY_NUM-1];
logic [1:0]                        update_counter_d;

wire [INDEX_WIDTH-1:0] lookup_index =
    lookup_pc_i[INDEX_WIDTH+1:2];
wire [TAG_WIDTH-1:0] lookup_tag =
    lookup_pc_i[31:INDEX_WIDTH+2];

    // Register BTB update inputs by 1 cycle to break m_EX/reg_pc -> counter_array path.
    logic                 upd_en_r;
    logic [31:0]          upd_pc_r;
    logic [31:0]          upd_target_r;
    logic                 upd_is_jump_r;
    logic                 upd_taken_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            upd_en_r      <= 1'b0;
            upd_pc_r      <= 32'b0;
            upd_target_r  <= 32'b0;
            upd_is_jump_r <= 1'b0;
            upd_taken_r   <= 1'b0;
        end else begin
            upd_en_r      <= update_en_i && (update_pc_i[1:0] == 2'b00);
            upd_pc_r      <= update_pc_i;
            upd_target_r  <= update_target_i;
            upd_is_jump_r <= update_is_jump_i;
            upd_taken_r   <= update_taken_i;
        end
    end

wire [INDEX_WIDTH-1:0] update_index =
    upd_pc_r[INDEX_WIDTH+1:2];
wire [TAG_WIDTH-1:0] update_tag =
    upd_pc_r[31:INDEX_WIDTH+2];
wire update_entry_matches = valid_array[update_index] &&
                            (tag_array[update_index] == update_tag) &&
                            !is_jump_array[update_index];

wire [TAG_WIDTH-1:0] rd_lookup_tag = tag_array[lookup_index];
logic                lookup_tag_eq;

generate
    if (TAG_WIDTH == 26) begin : g_tag26_eq
        wire [8:0] btb_eq_g = {
            (rd_lookup_tag[25:23] == lookup_tag[25:23]),
            (rd_lookup_tag[22:20] == lookup_tag[22:20]),
            (rd_lookup_tag[19:17] == lookup_tag[19:17]),
            (rd_lookup_tag[16:14] == lookup_tag[16:14]),
            (rd_lookup_tag[13:11] == lookup_tag[13:11]),
            (rd_lookup_tag[10: 8] == lookup_tag[10: 8]),
            (rd_lookup_tag[ 7: 5] == lookup_tag[ 7: 5]),
            (rd_lookup_tag[ 4: 2] == lookup_tag[ 4: 2]),
            (rd_lookup_tag[ 1: 0] == lookup_tag[ 1: 0])
        };
        wire btb_eq_lo = &btb_eq_g[4:0];
        wire btb_eq_hi = &btb_eq_g[8:5];
        assign lookup_tag_eq = btb_eq_lo & btb_eq_hi;
    end else begin : g_tag_eq_generic
        assign lookup_tag_eq = (rd_lookup_tag == lookup_tag);
    end
endgenerate

always_comb begin
    lookup_hit_o    = valid_array[lookup_index] &&
                      lookup_tag_eq &&
                      (lookup_pc_i[1:0] == 2'b00);
    lookup_is_jump_o = lookup_hit_o && is_jump_array[lookup_index];
    lookup_predict_taken_o = lookup_hit_o &&
                             (is_jump_array[lookup_index] ||
                              counter_array[lookup_index][1]);
    lookup_target_o = target_array[lookup_index];
end

always_comb begin
    // A newly allocated conditional branch starts as though a WNT counter
    // had just observed its first resolved outcome. Existing matching
    // conditional entries retain and update their local history.
    if (!update_entry_matches) begin
        update_counter_d = upd_taken_r ? WEAKLY_TAKEN
                                       : STRONGLY_NOT_TAKEN;
    end else begin
        case (counter_array[update_index])
            STRONGLY_NOT_TAKEN:
                update_counter_d = upd_taken_r ? WEAKLY_NOT_TAKEN
                                               : STRONGLY_NOT_TAKEN;
            WEAKLY_NOT_TAKEN:
                update_counter_d = upd_taken_r ? WEAKLY_TAKEN
                                               : STRONGLY_NOT_TAKEN;
            WEAKLY_TAKEN:
                update_counter_d = upd_taken_r ? STRONGLY_TAKEN
                                               : WEAKLY_NOT_TAKEN;
            STRONGLY_TAKEN:
                update_counter_d = upd_taken_r ? STRONGLY_TAKEN
                                               : WEAKLY_TAKEN;
            default:
                update_counter_d = upd_taken_r ? WEAKLY_TAKEN
                                               : STRONGLY_NOT_TAKEN;
        endcase
    end
end

    // Stage 2: pipeline BTB array write by 1 cycle to break upd_pc_r -> counter_array path.
    logic                   upd2_en_r;
    logic [INDEX_WIDTH-1:0] upd2_index_r;
    logic [TAG_WIDTH-1:0]   upd2_tag_r;
    logic [31:0]            upd2_target_r;
    logic                   upd2_is_jump_r;
    logic [1:0]             upd2_counter_r;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            upd2_en_r      <= 1'b0;
            upd2_index_r   <= '0;
            upd2_tag_r     <= '0;
            upd2_target_r  <= 32'b0;
            upd2_is_jump_r <= 1'b0;
            upd2_counter_r <= WEAKLY_NOT_TAKEN;
        end else begin
            upd2_en_r      <= upd_en_r;
            upd2_index_r   <= update_index;
            upd2_tag_r     <= update_tag;
            upd2_target_r  <= upd_target_r;
            upd2_is_jump_r <= upd_is_jump_r;
            upd2_counter_r <= upd_is_jump_r ? WEAKLY_NOT_TAKEN : update_counter_d;
        end
    end

integer entry;
always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        for (entry = 0; entry < ENTRY_NUM; entry = entry + 1)
            valid_array[entry] <= 1'b0;
    end else if (upd2_en_r) begin
        valid_array[upd2_index_r]   <= 1'b1;
        is_jump_array[upd2_index_r] <= upd2_is_jump_r;
        tag_array[upd2_index_r]     <= upd2_tag_r;
        target_array[upd2_index_r]  <= upd2_target_r;
        // The value is irrelevant for direct jumps, but initializing it keeps
        // the entry deterministic if its instruction type later changes.
        counter_array[upd2_index_r] <= upd2_counter_r;
    end
end

endmodule
