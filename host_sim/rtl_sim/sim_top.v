// Full-CPU simulation top for Verilator: CPU + I/D cache AXI bridges + NPU,
// with every AXI port exposed so the C++ testbench (sim_main.cpp) can act as
// DDR and UART. Same RTL as the board's MMIO block design, minus the Xilinx IP.
module sim_top (
    input clk,
    input rst_n,

    // I-cache AXI (read only, 256-bit)
    output [31:0]  i_araddr, output [7:0] i_arlen, output i_arvalid, input i_arready,
    input  [255:0] i_rdata,  input i_rlast, input i_rvalid, output i_rready,

    // D-cache AXI (256-bit)
    output [31:0]  d_awaddr, output [7:0] d_awlen, output d_awvalid, input d_awready,
    output [255:0] d_wdata,  output [31:0] d_wstrb, output d_wlast, output d_wvalid, input d_wready,
    input  d_bvalid, output d_bready,
    output [31:0]  d_araddr, output [7:0] d_arlen, output d_arvalid, input d_arready,
    input  [255:0] d_rdata,  input d_rlast, input d_rvalid, output d_rready,

    // NPU AXI (32-bit)
    output [31:0] n_awaddr, output [7:0] n_awlen, output n_awvalid, input n_awready,
    output [31:0] n_wdata,  output [3:0] n_wstrb, output n_wlast, output n_wvalid, input n_wready,
    input  n_bvalid, output n_bready,
    output [31:0] n_araddr, output [7:0] n_arlen, output n_arvalid, input n_arready,
    input  [31:0] n_rdata,  input n_rlast, input n_rvalid, output n_rready,

    // CPU AXI-lite (UART / MMIO)
    output m_awvalid, input m_awready, output [31:0] m_awaddr,
    output m_wvalid,  input m_wready,  output [31:0] m_wdata, output [3:0] m_wstrb,
    input  m_bvalid,  output m_bready,
    output m_arvalid, input m_arready, output [31:0] m_araddr,
    input  m_rvalid,  output m_rready, input [31:0] m_rdata,

    // debug: instruction leaving EX this cycle
    output [31:0] dbg_ex_pc,
    output        dbg_ex_retire
);
    assign dbg_ex_pc     = u_cpu.u_Backend.EX_pc_out;
    assign dbg_ex_retire = u_cpu.u_Backend.EX_has_result;
    wire        ibus_rm_rdy, ibus_rm_success, ibus_rm_complete, ibus_req_rm;
    wire [255:0] ibus_rm_data;
    wire [31:0] ibus_rm_addr;
    wire [31:0] dbus_rm_addr;
    wire        dbus_rm_rdy, dbus_rm_success, dbus_rm_complete, dbus_rm_vld;
    wire [255:0] dbus_rm_data, dbus_wm_data;
    wire        dbus_wm_rdy, dbus_wm_vld, dbus_wm_success, dbus_wm_complete;
    wire [31:0] npu_rs1, npu_rs2, npu_out, npu_funct7;
    wire        npu_start, npu_done;
    wire [3:0]  npu_funct3;

    CPU u_cpu (
        .clk(clk), .rst_n(rst_n),
        .ibus_rm_rdy(ibus_rm_rdy), .ibus_rm_success(ibus_rm_success),
        .ibus_rm_complete(ibus_rm_complete), .ibus_rm_data(ibus_rm_data),
        .ibus_req_rm(ibus_req_rm), .ibus_rm_addr(ibus_rm_addr),
        .dbus_rm_addr(dbus_rm_addr), .dbus_rm_rdy(dbus_rm_rdy), .dbus_rm_data(dbus_rm_data),
        .dbus_rm_success(dbus_rm_success), .dbus_rm_complete(dbus_rm_complete),
        .dbus_rm_vld(dbus_rm_vld), .dbus_wm_rdy(dbus_wm_rdy), .dbus_wm_data(dbus_wm_data),
        .dbus_wm_vld(dbus_wm_vld), .dbus_wm_success(dbus_wm_success),
        .dbus_wm_complete(dbus_wm_complete),
        .m_axi_lite_awvalid(m_awvalid), .m_axi_lite_awready(m_awready), .m_axi_lite_awaddr(m_awaddr),
        .m_axi_lite_wvalid(m_wvalid), .m_axi_lite_wready(m_wready), .m_axi_lite_wdata(m_wdata),
        .m_axi_lite_wstrb(m_wstrb), .m_axi_lite_bvalid(m_bvalid), .m_axi_lite_bready(m_bready),
        .m_axi_lite_bresp(2'b00), .m_axi_lite_arvalid(m_arvalid), .m_axi_lite_arready(m_arready),
        .m_axi_lite_araddr(m_araddr), .m_axi_lite_rvalid(m_rvalid), .m_axi_lite_rready(m_rready),
        .m_axi_lite_rdata(m_rdata), .m_axi_lite_rresp(2'b00),
        .npu_rs1(npu_rs1), .npu_rs2(npu_rs2), .npu_out(npu_out), .npu_start(npu_start),
        .npu_done(npu_done), .npu_funct3(npu_funct3), .npu_funct7(npu_funct7)
    );

    icache_axiBus_bridge u_ibridge (
        .aclk(clk), .aresetn(rst_n),
        .mem_addr(ibus_rm_addr), .rm_rdy(ibus_rm_rdy), .req_rm(ibus_req_rm),
        .rm_data(ibus_rm_data), .rm_success(ibus_rm_success), .rm_complete(ibus_rm_complete),
        .M_AXI_ARADDR(i_araddr), .M_AXI_ARLEN(i_arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(i_arvalid), .M_AXI_ARREADY(i_arready),
        .M_AXI_RDATA(i_rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(i_rlast),
        .M_AXI_RVALID(i_rvalid), .M_AXI_RREADY(i_rready)
    );

    dcache_axiBus_bridge u_dbridge (
        .aclk(clk), .aresetn(rst_n),
        .mem_addr(dbus_rm_addr), .rm_rdy(dbus_rm_rdy), .rm_vld(dbus_rm_vld),
        .rm_data(dbus_rm_data), .rm_success(dbus_rm_success), .rm_complete(dbus_rm_complete),
        .wm_rdy(dbus_wm_rdy), .wm_vld(dbus_wm_vld), .wm_data(dbus_wm_data),
        .wm_success(dbus_wm_success), .wm_complete(dbus_wm_complete),
        .M_AXI_AWADDR(d_awaddr), .M_AXI_AWLEN(d_awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(d_awvalid), .M_AXI_AWREADY(d_awready),
        .M_AXI_WDATA(d_wdata), .M_AXI_WSTRB(d_wstrb), .M_AXI_WLAST(d_wlast),
        .M_AXI_WVALID(d_wvalid), .M_AXI_WREADY(d_wready),
        .M_AXI_BRESP(2'b00), .M_AXI_BVALID(d_bvalid), .M_AXI_BREADY(d_bready),
        .M_AXI_ARADDR(d_araddr), .M_AXI_ARLEN(d_arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(d_arvalid), .M_AXI_ARREADY(d_arready), .M_AXI_RID(4'd0),
        .M_AXI_RDATA(d_rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(d_rlast),
        .M_AXI_RVALID(d_rvalid), .M_AXI_RREADY(d_rready)
    );

    NPU u_npu (
        .clk(clk), .rst_n(rst_n),
        .rs1_i(npu_rs1), .rs2_i(npu_rs2), .NPU_out(npu_out), .NPU_start(npu_start),
        .NPU_done(npu_done), .funct3_i(npu_funct3), .funct7_i(npu_funct7),
        .M_AXI_AWADDR(n_awaddr), .M_AXI_AWLEN(n_awlen), .M_AXI_AWSIZE(), .M_AXI_AWBURST(),
        .M_AXI_AWLOCK(), .M_AXI_AWCACHE(), .M_AXI_AWPROT(), .M_AXI_AWQOS(), .M_AXI_AWUSER(),
        .M_AXI_AWVALID(n_awvalid), .M_AXI_AWREADY(n_awready),
        .M_AXI_WDATA(n_wdata), .M_AXI_WSTRB(n_wstrb), .M_AXI_WLAST(n_wlast), .M_AXI_WVALID(n_wvalid),
        .M_AXI_WREADY(n_wready), .M_AXI_BRESP(2'b00), .M_AXI_BVALID(n_bvalid), .M_AXI_BREADY(n_bready),
        .M_AXI_ARADDR(n_araddr), .M_AXI_ARLEN(n_arlen), .M_AXI_ARSIZE(), .M_AXI_ARBURST(),
        .M_AXI_ARLOCK(), .M_AXI_ARCACHE(), .M_AXI_ARPROT(), .M_AXI_ARQOS(), .M_AXI_ARUSER(),
        .M_AXI_ARVALID(n_arvalid), .M_AXI_ARREADY(n_arready),
        .M_AXI_RID(4'd0), .M_AXI_RDATA(n_rdata), .M_AXI_RRESP(2'b00), .M_AXI_RLAST(n_rlast),
        .M_AXI_RVALID(n_rvalid), .M_AXI_RREADY(n_rready)
    );
endmodule
