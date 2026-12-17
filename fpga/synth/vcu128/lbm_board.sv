// The board design without clocks and HBM IP: lbm_top with NCU units on
// AXI ports 0..NP2-1 (NP2 = 2*NL*NCU, NL lanes per buffer) and the host link
// (uart_host). The host has port NP2 of its own while NP2 < 16 (one HBM
// stack has 16 ports); otherwise it shares port 0 with unit 0 and gets it
// only while no run is in progress (it loads, starts and reads back between
// runs: its writes have all been answered before it starts a run, and a run
// ends only when every write of the units has been answered). Used by the
// VCU128 top (gen_top.py) and by the board testbench (tb/tb_board.cpp), so
// that the host program runs unchanged against both.
//
// Two byte-level I2C masters (rtl/i2c_byte.sv) for the board's I2C buses
// (board power through the INA226 monitors and the PMBus regulators).
// They sit beside lbm_top on the register bus:
// a write to I2C0 (0x0E8) or I2C1 (0x0EC) is a command, a read is the
// status (lbm_top accepts and ignores these addresses; the read data is
// replaced here). Usable during a run.
module lbm_board
    import lbm_lat_pkg::*;
#(
    parameter int NCU    = 2,
    parameter int AW     = 33,
    parameter int MAX_NX = 1024,
    parameter int MAX_NY = 1024,
    parameter int DIV    = 50,
    parameter int TIMEOUT = 30_000_000,
    parameter int MX     = 0,            // cell-block storage (lbm_cu.sv): one lane
    parameter int PACK   = 0,            // packed rows (lbm_cu.sv: MX = 1, or dense FP32 with MX = 0)
    parameter int MAXBEATS = 16,         // beats per burst (lbm_cu.sv)
    parameter int REF    = 0,            // tile reference (lbm_top.sv, MX = 1, PACK = 1)
    localparam int NL    = (MX != 0 || PACK != 0) ? 1 : RECW / 256,
    localparam int NP2   = 2 * NL * NCU,
    localparam bit SHARE = NP2 >= 16,
    localparam int NP    = SHARE ? NP2 : NP2 + 1
) (
    input  logic                 clk,
    input  logic                 rst,
    input  logic                 hbm_ready,
    input  logic                 uart_rxd,
    output logic                 uart_txd,
    input  logic [1:0]           i2c_scl_i,
    input  logic [1:0]           i2c_sda_i,
    output logic [1:0]           i2c_scl_oe,   // 1: pull low
    output logic [1:0]           i2c_sda_oe,
    output logic [NP-1:0][AW-1:0] m_araddr,
    output logic [NP-1:0][7:0]    m_arlen,
    output logic [NP-1:0]         m_arvalid,
    input  logic [NP-1:0]         m_arready,
    input  logic [NP-1:0][255:0]  m_rdata,
    input  logic [NP-1:0][1:0]    m_rresp,
    input  logic [NP-1:0]         m_rlast,
    input  logic [NP-1:0]         m_rvalid,
    output logic [NP-1:0]         m_rready,
    output logic [NP-1:0][AW-1:0] m_awaddr,
    output logic [NP-1:0][7:0]    m_awlen,
    output logic [NP-1:0]         m_awvalid,
    input  logic [NP-1:0]         m_awready,
    output logic [NP-1:0][255:0]  m_wdata,
    output logic [NP-1:0]         m_wlast,
    output logic [NP-1:0]         m_wvalid,
    input  logic [NP-1:0]         m_wready,
    input  logic [NP-1:0][1:0]    m_bresp,
    input  logic [NP-1:0]         m_bvalid,
    output logic [NP-1:0]         m_bready
);
    logic [11:0] t_awaddr, t_araddr;
    logic [31:0] t_wdata, t_rdata, top_rdata;
    logic [1:0]  t_bresp, t_rresp;
    logic t_awvalid, t_awready, t_wvalid, t_wready, t_bvalid, t_bready;
    logic t_arvalid, t_arready, t_rvalid, t_rready;
    logic run_busy;

    // host side
    logic [AW-1:0] h_araddr, h_awaddr;
    logic [255:0]  h_rdata, h_wdata;
    logic [1:0]    h_rresp, h_bresp;
    logic h_arvalid, h_arready, h_rvalid, h_rready, h_awvalid, h_awready;
    logic h_wvalid, h_wready, h_bvalid, h_bready;
    // unit side
    logic [NP2-1:0][AW-1:0] l_araddr, l_awaddr;
    logic [NP2-1:0][7:0]    l_arlen, l_awlen;
    logic [NP2-1:0]         l_arvalid, l_arready, l_rlast, l_rvalid, l_rready;
    logic [NP2-1:0]         l_awvalid, l_awready, l_wlast, l_wvalid, l_wready, l_bvalid, l_bready;
    logic [NP2-1:0][255:0]  l_rdata, l_wdata;

    uart_host #(.AW(AW), .DIV(DIV), .TIMEOUT(TIMEOUT)) u_host (
        .clk, .rst, .hbm_ready, .rxd(uart_rxd), .txd(uart_txd),
        .t_awaddr, .t_awvalid, .t_awready, .t_wdata, .t_wvalid, .t_wready, .t_bvalid, .t_bready,
        .t_araddr, .t_arvalid, .t_arready, .t_rdata, .t_rvalid, .t_rready,
        .m_araddr(h_araddr), .m_arvalid(h_arvalid), .m_arready(h_arready),
        .m_rdata(h_rdata), .m_rresp(h_rresp), .m_rvalid(h_rvalid), .m_rready(h_rready),
        .m_awaddr(h_awaddr), .m_awvalid(h_awvalid), .m_awready(h_awready),
        .m_wdata(h_wdata), .m_wvalid(h_wvalid), .m_wready(h_wready),
        .m_bresp(h_bresp), .m_bvalid(h_bvalid), .m_bready(h_bready));

    lbm_top #(.NCU(NCU), .AW(AW), .MAX_NX(MAX_NX), .MAX_NY(MAX_NY), .MX(MX), .PACK(PACK), .MAXBEATS(MAXBEATS), .REF(REF)) u_lbm (
        .clk, .rst, .run_busy,
        .s_awaddr(t_awaddr), .s_awvalid(t_awvalid), .s_awready(t_awready),
        .s_wdata(t_wdata), .s_wvalid(t_wvalid), .s_wready(t_wready),
        .s_bresp(t_bresp), .s_bvalid(t_bvalid), .s_bready(t_bready),
        .s_araddr(t_araddr), .s_arvalid(t_arvalid), .s_arready(t_arready),
        .s_rdata(top_rdata), .s_rresp(t_rresp), .s_rvalid(t_rvalid), .s_rready(t_rready),
        .m_araddr(l_araddr), .m_arlen(l_arlen), .m_arvalid(l_arvalid),
        .m_arready(l_arready), .m_rdata(l_rdata), .m_rlast(l_rlast),
        .m_rvalid(l_rvalid), .m_rready(l_rready),
        .m_awaddr(l_awaddr), .m_awlen(l_awlen), .m_awvalid(l_awvalid),
        .m_awready(l_awready), .m_wdata(l_wdata), .m_wlast(l_wlast),
        .m_wvalid(l_wvalid), .m_wready(l_wready),
        .m_bvalid(l_bvalid), .m_bready(l_bready));

    // I2C masters at 0x0E8 / 0x0EC (lbm_top takes address and data together)
    localparam int I2C_Q = DIV * 15;   // DIV = CORE_MHZ / 6: quarter bit at 100 kHz
    logic [1:0]       i2c_v;
    logic [1:0][31:0] i2c_stat;
    logic [1:0]       r_i2c;           // the read in flight is an I2C status
    always_ff @(posedge clk) begin
        for (int b = 0; b < 2; b++)
            i2c_v[b] <= t_awvalid && t_wvalid && t_awready && t_awaddr == 12'(12'h0E8 + 4 * b);
        if (t_arvalid && t_arready)
            for (int b = 0; b < 2; b++) r_i2c[b] <= t_araddr == 12'(12'h0E8 + 4 * b);
    end
    logic [11:0] i2c_cmd;
    always_ff @(posedge clk) i2c_cmd <= t_wdata[11:0];
    for (genvar b = 0; b < 2; b++) begin : g_i2c
        i2c_byte #(.Q(I2C_Q), .TMO(DIV * 6 * 25_000)) u_i2c (   // 25 ms
            .clk, .rst, .cmd_v(i2c_v[b]), .cmd(i2c_cmd), .stat(i2c_stat[b]),
            .scl_i(i2c_scl_i[b]), .sda_i(i2c_sda_i[b]),
            .scl_oe(i2c_scl_oe[b]), .sda_oe(i2c_sda_oe[b]));
    end
    assign t_rdata = r_i2c[0] ? i2c_stat[0] : r_i2c[1] ? i2c_stat[1] : top_rdata;

    // port H: the host's own port, or port 0 shared with unit 0
    localparam int H = SHARE ? 0 : NP2;
    logic host_on;                     // port H belongs to the host
    assign host_on = SHARE ? !run_busy : 1'b1;
    always_comb begin
        m_araddr = '0; m_arlen = '0; m_arvalid = '0; m_rready = '1;
        m_awaddr = '0; m_awlen = '0; m_awvalid = '0; m_wdata = '0; m_wlast = '1;
        m_wvalid = '0; m_bready = '1;
        for (int p = 0; p < NP2; p++) begin
            logic u_on;
            u_on = !(SHARE && p == H) || !host_on;
            m_araddr[p]  = l_araddr[p];  m_arlen[p] = l_arlen[p];
            m_arvalid[p] = u_on && l_arvalid[p];
            m_rready[p]  = l_rready[p];
            m_awaddr[p]  = l_awaddr[p];  m_awlen[p] = l_awlen[p];
            m_awvalid[p] = u_on && l_awvalid[p];
            m_wdata[p]   = l_wdata[p];   m_wlast[p] = l_wlast[p];
            m_wvalid[p]  = u_on && l_wvalid[p];
            m_bready[p]  = l_bready[p];
            l_arready[p] = u_on && m_arready[p];
            l_rdata[p]   = m_rdata[p];   l_rlast[p] = m_rlast[p];
            l_rvalid[p]  = u_on && m_rvalid[p];
            l_awready[p] = u_on && m_awready[p];
            l_wready[p]  = u_on && m_wready[p];
            l_bvalid[p]  = u_on && m_bvalid[p];
        end
        if (host_on) begin
            m_araddr[H]  = h_araddr;  m_arvalid[H] = h_arvalid; m_rready[H] = h_rready;
            m_awaddr[H]  = h_awaddr;  m_awvalid[H] = h_awvalid;
            m_wdata[H]   = h_wdata;   m_wvalid[H]  = h_wvalid;  m_bready[H] = h_bready;
            m_arlen[H]   = 8'd0;      m_awlen[H]   = 8'd0;      m_wlast[H]  = 1'b1;
        end
        h_arready = host_on && m_arready[H];
        h_rdata   = m_rdata[H];  h_rresp = m_rresp[H];
        h_rvalid  = host_on && m_rvalid[H];
        h_awready = host_on && m_awready[H];
        h_wready  = host_on && m_wready[H];
        h_bresp   = m_bresp[H];
        h_bvalid  = host_on && m_bvalid[H];
    end
    wire unused = &{1'b0, t_bresp, t_rresp, m_rresp, m_bresp, m_rlast[NP-1]};
endmodule
