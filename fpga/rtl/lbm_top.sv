// NCU compute units over 2*NL*NCU AXI4 ports (HBM pseudo-channels), with
// the step controller and an AXI4-Lite register file. NL = RECW/DW lanes:
// a buffer is split in NL lanes, one pseudo-channel each (lbm_cu).
//
// The lattice is cut in slabs along its slowest axis (rows in 2D, planes in
// 3D), one per unit. Unit k uses ports P0 = 2*NL*k and up: buffer A behind
// ports P0..P0+NL-1 (lane j behind P0+j), buffer B behind P0+NL..P0+2*NL-1.
// Step 0 reads A and writes B, step 1 reads B and writes A, and so on: each
// port only reads or only writes during a step. Base and halo registers are
// lane-0 addresses; lane j is LANE_STRIDE bytes further. The halo row or
// plane of a slab is read from the neighbour's buffer (through the HBM
// switch); the host gives its address for each buffer. All units start a
// step together and the next step starts when all have finished (barrier).
//
// Registers (32 bits, byte addresses):
//   0x000 CTRL     write bit 0 = 1: start (steps from STEPS)
//   0x004 STATUS   bit 0 busy, bit 1 done (cleared by a start)
//   0x008 CYCLES   cycles of the last run, low word; 0x00C high word
//   0x010 STEPS    0x014 NX    0x018 NY (rows of a plane, 3D)
//   0x01C OM       0x020 CS    0x024..0x02C HALFF0..2   0x030..0x038 F0..2
//   0x040 + 4q     CF[q]
//   0x03C INFO     read only: NCU in bits 7:0, Q in 15:8, D in 23:16
//   0x090/0x094 RBEATS, 0x098/0x09C WBEATS: data beats read and written on
//                  all ports during the last run (low/high words), cleared
//                  by a start
//   0x100 + 0x40k  unit k: +0x00 NLOC, +0x08/0x0C BASE_A, +0x10/0x14 BASE_B,
//                  +0x18/0x1C HALO_A_LO, +0x20/0x24 HALO_A_HI,
//                  +0x28/0x2C HALO_B_LO, +0x30/0x34 HALO_B_HI (low/high words),
//                  +0x38 CBASE (mx: lattice index of the slab's first cell)
// Storage mx (MX = 1, model/lbmref.c sim_step_mx): 0x0A0 E, 0x0A4 STEP0 (steps
// done before this run: the first step of the run is number STEP0 + 1),
// 0x0A8/0x0AC FX18, 0x0B0/0x0B4 FY18 (low/high words), 0x0C0 + 4q MWK1[q];
// INFO bits 31:24 = MX; STATUS bit 2 = encoder error (sticky until reset).
// Packed rows (PACK = 1; INFO bit 25): a row of nx cells takes a region
// of ceil(PW nx / 256) beats, PW = 166 with MX = 1 and 289 with MX = 0
// (dense FP32 rows, D2Q9; one lane) (so the halo addresses step by that), and each
// unit keeps the beats used by each of its rows, per buffer:
//   0x0F0 PK_SEL   unit in bits 31:24, buffer (0 = A) in bit 16, row of the
//                  slab in bits 15:0
//   0x0F4 PK_LEN   write: beats of that row; read: the same, valid from 8
//                  cycles after PK_SEL was written. Only with no run in progress,
//                  and after the unit's NLOC (its first and last rows are the
//                  halo lengths of its neighbours).
// Tile reference (REF = 1, MX = 1 and PACK = 1; INFO bit 26): the slab of a unit must start on a multiple of
// B = 4 rows (its tiles are then the lattice's tiles, rows of tiles TROW0 =
// sum of the NLOC before it / B on).
//   0x0B8 REFC     bits 3:0 the refresh period K (1..15, reset 4), bits 9:8
//                  the mode (0 off: sigma = 0; 1 equilibrium of the tile; 2
//                  random, as LBM_MX_REF). The store of step t (STEP0 + 1
//                  for the first of a run) refreshes sigma_enc when t mod K
//                  == 0 (the absolute step: K is applied to STEP0 + 1 at the
//                  start of a run, by a 32-cycle division).
//   0x0F8 SIG_SEL  tile column in bits 11:0, lattice row of tiles in 23:12,
//                  table in bit 28 (0 sigma_dec, 1 sigma_enc: what the next
//                  store decodes / encodes with); bit 31 = 1 also resets the
//                  roles of the three banks (before loading both tables).
//                  Selects direction q = 0.
//   0x0FC SIG_DATA write: sigma_q of the selected entry (low 20 bits), then
//                  q + 1; the ninth write stores the entry (in the owning
//                  unit, and in the halo copies of its neighbours when the
//                  row of tiles is the first or last of its slab). Read:
//                  sigma_q (sign-extended), then q + 1; valid from 8 cycles
//                  after SIG_SEL was written. Only with no run in progress.
//   STATUS bit 3:  tile reference error (sticky until reset): a decoded k
//                  outside 18 bits, a tile sum outside the range of the
//                  division, |J| >= 2^16, or a sigma outside 20 bits.
// 0x0E8 and 0x0EC are the board's I2C masters (synth/vcu128/lbm_board.sv).
// The roles of the banks rotate after each step: sigma_dec <- sigma_enc, and
// on a refresh step sigma_enc <- sigma_new (lbm_ref).
module lbm_top
    import lbm_lat_pkg::*;
#(
    parameter int NCU      = 2,
    parameter int DW       = 256,
    parameter int AW       = 34,
    parameter int MAX_NX   = 1024,
    parameter int MAX_NY   = 1024,
    parameter string PB_STYLE = "ultra",
    parameter int SLICE    = 3,          // register slices per AXI channel (SLR crossing)
    parameter longint LANE_STRIDE = 64'd1 << 28,
    parameter int MX       = 0,          // cell-block storage of CCS (lbm_cu)
    parameter int PACK     = 0,          // packed rows (lbm_cu; MX = 1, or dense FP32 with MX = 0)
    parameter int MAXBEATS = 16,         // beats per burst (lbm_cu); the input FIFO holds 4 bursts
    parameter int REF      = 0,          // tile reference (lbm_cu, lbm_ref; MX = 1, PACK = 1)
    localparam int RB      = 4,          // tile side B
    localparam int RTXW    = $clog2(MAX_NX / RB) > 0 ? $clog2(MAX_NX / RB) : 1,
    localparam int RTYW    = $clog2((MAX_NY + RB - 1) / RB) > 0 ? $clog2((MAX_NY + RB - 1) / RB) : 1,
    localparam int NL      = PACK != 0 ? 1 : (MX != 0 ? 256 : RECW) / DW,  // lanes per buffer
    localparam int NP2     = 2 * NL * NCU
) (
    input  logic                 clk,
    input  logic                 rst,
    output logic                 run_busy,     // a run is in progress (ports in use)
    // AXI4-Lite slave
    input  logic [11:0]          s_awaddr,
    input  logic                 s_awvalid,
    output logic                 s_awready,
    input  logic [31:0]          s_wdata,
    input  logic                 s_wvalid,
    output logic                 s_wready,
    output logic [1:0]           s_bresp,
    output logic                 s_bvalid,
    input  logic                 s_bready,
    input  logic [11:0]          s_araddr,
    input  logic                 s_arvalid,
    output logic                 s_arready,
    output logic [31:0]          s_rdata,
    output logic [1:0]           s_rresp,
    output logic                 s_rvalid,
    input  logic                 s_rready,
    // AXI4 masters, one per pseudo-channel
    output logic [NP2-1:0][AW-1:0] m_araddr,
    output logic [NP2-1:0][7:0]    m_arlen,
    output logic [NP2-1:0]         m_arvalid,
    input  logic [NP2-1:0]         m_arready,
    input  logic [NP2-1:0][DW-1:0] m_rdata,
    input  logic [NP2-1:0]         m_rlast,
    input  logic [NP2-1:0]         m_rvalid,
    output logic [NP2-1:0]         m_rready,
    output logic [NP2-1:0][AW-1:0] m_awaddr,
    output logic [NP2-1:0][7:0]    m_awlen,
    output logic [NP2-1:0]         m_awvalid,
    input  logic [NP2-1:0]         m_awready,
    output logic [NP2-1:0][DW-1:0] m_wdata,
    output logic [NP2-1:0]         m_wlast,
    output logic [NP2-1:0]         m_wvalid,
    input  logic [NP2-1:0]         m_wready,
    input  logic [NP2-1:0]         m_bvalid,
    output logic [NP2-1:0]         m_bready
);
    // ------------------------------------------------------------ registers
    logic [31:0] steps, nx, ny, om, cs;
    logic [2:0][31:0] halfF, Fc;
    logic [Q-1:0][31:0] cF;
    logic [NCU-1:0][15:0] nloc;
    logic [NCU-1:0][AW-1:0] base_a, base_b, halo_a_lo, halo_a_hi, halo_b_lo, halo_b_hi;
    logic [63:0] cycles;
    logic [47:0] rbeats, wbeats;
    logic [5:0] mx_E;
    logic [31:0] mx_step0;
    logic [63:0] mx_Fx18, mx_Fy18;
    logic [8:0][19:0] mx_mwk1;
    logic [NCU-1:0][31:0] mx_cbase;
    logic [NCU-1:0] mx_errs;
    logic mx_err;
    logic busy, done_flag, start_req;
    logic [31:0] pk_sel;
    logic [15:0] pk_wd;
    logic pk_we;
    logic [NCU-1:0][15:0] pk_hq, pk_hq_l;   // a unit's table read, and its copy here
    logic [15:0] pk_hq_t;
    logic [NCU-1:0][1:0][15:0] pk_first, pk_last;
    // tile reference
    logic [3:0]  ref_K;
    logic [1:0]  ref_mode;
    logic [11:0] sig_tx, sig_ty;
    logic        sig_tab;
    logic [3:0]  sig_q;
    logic        sig_rinc, sig_commit, roles_rst;
    logic [8:0][19:0] sig_wbuf, sig_hold;
    logic [1:0]  bdec, benc, bnew;
    logic [31:0] rquo;
    logic [3:0]  rmod;
    logic [NCU-1:0] ref_errs;
    logic        ref_err;
    logic [NCU-1:0][15:0] trow0, ntr;
    logic [NCU-1:0] sig_own;
    logic [NCU-1:0][8:0][19:0] sig_hrd;
    logic [NCU-1:0] lk_first, lk_last;
    logic [NCU-1:0][RTXW-1:0] lk_tx;
    logic [NCU-1:0][1:0] lk_bank;
    logic [NCU-1:0][8:0][19:0] lk_d;

    function automatic logic [AW-1:0] set_word(logic [AW-1:0] r, logic hi, logic [31:0] v);
        logic [63:0] x;
        x = 64'(r);
        if (hi) x[63:32] = v; else x[31:0] = v;
        return AW'(x);
    endfunction

    // write channel: take address and data together
    assign s_awready = s_awvalid && s_wvalid && !s_bvalid;
    assign s_wready  = s_awready;
    assign s_bresp   = 2'b00;
    always_ff @(posedge clk) begin
        if (rst) begin
            s_bvalid <= 1'b0; start_req <= 1'b0; pk_we <= 1'b0;
            ref_K <= 4'd4; ref_mode <= 2'd0; sig_q <= '0; sig_commit <= 1'b0; roles_rst <= 1'b0;
        end else begin
            start_req <= 1'b0;
            pk_we <= 1'b0;
            sig_commit <= 1'b0;
            roles_rst <= 1'b0;
            if (sig_rinc) sig_q <= sig_q == 4'd8 ? 4'd0 : sig_q + 1'b1;
            if (s_bvalid && s_bready) s_bvalid <= 1'b0;
            if (s_awready) begin
                logic [11:0] a;
                a = s_awaddr;
                s_bvalid <= 1'b1;
                if (a < 12'h100) begin
                    case (a)
                    12'h000: start_req <= s_wdata[0];
                    12'h010: steps <= s_wdata;
                    12'h014: nx <= s_wdata;
                    12'h018: ny <= s_wdata;
                    12'h01C: om <= s_wdata;
                    12'h020: cs <= s_wdata;
                    12'h024: halfF[0] <= s_wdata;
                    12'h028: halfF[1] <= s_wdata;
                    12'h02C: halfF[2] <= s_wdata;
                    12'h030: Fc[0] <= s_wdata;
                    12'h034: Fc[1] <= s_wdata;
                    12'h038: Fc[2] <= s_wdata;
                    12'h0A0: mx_E <= s_wdata[5:0];
                    12'h0A4: mx_step0 <= s_wdata;
                    12'h0A8: mx_Fx18[31:0] <= s_wdata;
                    12'h0AC: mx_Fx18[63:32] <= s_wdata;
                    12'h0B0: mx_Fy18[31:0] <= s_wdata;
                    12'h0B4: mx_Fy18[63:32] <= s_wdata;
                    12'h0F0: pk_sel <= s_wdata;
                    12'h0B8: begin ref_K <= s_wdata[3:0]; ref_mode <= s_wdata[9:8]; end
                    12'h0F8: begin
                        sig_tx <= s_wdata[11:0]; sig_ty <= s_wdata[23:12]; sig_tab <= s_wdata[28];
                        sig_q <= '0; roles_rst <= s_wdata[31];
                    end
                    12'h0FC: begin
                        sig_wbuf[sig_q] <= s_wdata[19:0];
                        sig_q <= sig_q == 4'd8 ? 4'd0 : sig_q + 1'b1;
                        sig_commit <= sig_q == 4'd8;
                    end
                    12'h0F4: begin pk_wd <= s_wdata[15:0]; pk_we <= 1'b1; end
                    default: begin
                        if (a >= 12'h040 && ((32'(a) - 32'h040) >> 2) < Q) cF[(32'(a) - 32'h040) >> 2] <= s_wdata;
                        if (a >= 12'h0C0 && ((32'(a) - 32'h0C0) >> 2) < 9) mx_mwk1[(32'(a) - 32'h0C0) >> 2] <= s_wdata[19:0];
                    end
                    endcase
                end else if (((32'(a) - 32'h100) >> 6) < NCU) begin
                    int k;
                    k = int'((32'(a) - 32'h100) >> 6);
                    case (a[5:0])
                    6'h00: nloc[k] <= s_wdata[15:0];
                    6'h08, 6'h0C: base_a[k]    <= set_word(base_a[k],    a[2], s_wdata);
                    6'h10, 6'h14: base_b[k]    <= set_word(base_b[k],    a[2], s_wdata);
                    6'h18, 6'h1C: halo_a_lo[k] <= set_word(halo_a_lo[k], a[2], s_wdata);
                    6'h20, 6'h24: halo_a_hi[k] <= set_word(halo_a_hi[k], a[2], s_wdata);
                    6'h28, 6'h2C: halo_b_lo[k] <= set_word(halo_b_lo[k], a[2], s_wdata);
                    6'h30, 6'h34: halo_b_hi[k] <= set_word(halo_b_hi[k], a[2], s_wdata);
                    6'h38: mx_cbase[k] <= s_wdata;
                    default: ;
                    endcase
                end
            end
        end
    end

    // read channel
    assign s_arready = s_arvalid && !s_rvalid;
    assign s_rresp   = 2'b00;
    always_ff @(posedge clk) begin
        if (rst) s_rvalid <= 1'b0;
        else begin
            if (s_rvalid && s_rready) s_rvalid <= 1'b0;
            if (s_arready) begin
                s_rvalid <= 1'b1;
                case (s_araddr)
                12'h004: s_rdata <= {28'd0, ref_err, mx_err, done_flag, busy};
                12'h008: s_rdata <= cycles[31:0];
                12'h00C: s_rdata <= cycles[63:32];
                12'h010: s_rdata <= steps;
                12'h090: s_rdata <= rbeats[31:0];
                12'h094: s_rdata <= 32'(rbeats[47:32]);
                12'h098: s_rdata <= wbeats[31:0];
                12'h09C: s_rdata <= 32'(wbeats[47:32]);
                12'h03C: s_rdata <= {8'(MX | (PACK << 1) | (REF << 2)), 8'(D), 8'(Q), 8'(NCU)};
                12'h0F4: s_rdata <= 32'(pk_hq_t);
                12'h0B8: s_rdata <= {22'd0, ref_mode, 4'd0, ref_K};
                12'h0F8: s_rdata <= {3'd0, sig_tab, 4'd0, sig_ty, sig_tx};
                12'h0FC: s_rdata <= 32'($signed(sig_hold[sig_q]));
                default: s_rdata <= 32'hdead_beef;
                endcase
            end
        end
    end

    assign sig_rinc = s_arready && s_araddr == 12'h0FC;
    assign run_busy = busy;
    always_ff @(posedge clk) pk_hq_t <= pk_hq_l[pk_sel[31:24] < NCU ? pk_sel[31:24] : 8'd0];

    // ------------------------------------------------------------ HBM beat counters
    // handshakes registered, counted, then accumulated (three stages, off the
    // AXI paths); the run's last beats are counted before DONE is read
    logic [NP2-1:0] hs_r, hs_w;
    logic [$clog2(NP2+1)-1:0] n_r, n_w;
    always_ff @(posedge clk) begin
        hs_r <= m_rvalid & m_rready;
        hs_w <= m_wvalid & m_wready;
        n_r <= $countones(hs_r);
        n_w <= $countones(hs_w);
        if (rst || (start_req && !busy)) begin
            rbeats <= '0; wbeats <= '0;
        end else begin
            rbeats <= rbeats + 48'(n_r);
            wbeats <= wbeats + 48'(n_w);
        end
    end

    // ------------------------------------------------------------ step controller
    logic [31:0] step;
    logic par;                         // 0: read A, write B; 1: read B, write A
    logic cu_start;
    logic [NCU-1:0] cu_busy, cu_done, finished;
    typedef enum logic [1:0] {C_IDLE, C_LAUNCH, C_WAIT, C_DIV} cst_t;
    cst_t cst;
    // refresh phase: (STEP0 + 1) / K and mod K at the start of a run (restoring
    // division, one bit a cycle), then one step at a time
    logic [31:0] dvd;
    logic [4:0]  dcnt;
    logic [3:0]  kk;
    assign kk = ref_K == 4'd0 ? 4'd1 : ref_K;

    always_ff @(posedge clk) begin
        if (rst) begin
            cst <= C_IDLE; busy <= 1'b0; done_flag <= 1'b0; cu_start <= 1'b0; mx_err <= 1'b0;
            cycles <= '0; ref_err <= 1'b0;
            bdec <= 2'd0; benc <= 2'd1; bnew <= 2'd2;
        end else begin
            cu_start <= 1'b0;
            if (busy) cycles <= cycles + 1;
            if (|mx_errs) mx_err <= 1'b1;
            if (|ref_errs) ref_err <= 1'b1;
            if (roles_rst && !busy) begin bdec <= 2'd0; benc <= 2'd1; bnew <= 2'd2; end
            case (cst)
            C_IDLE: if (start_req) begin
                mx_err <= 1'b0;
                busy <= 1'b1; done_flag <= 1'b0; cycles <= '0;
                step <= '0; par <= 1'b0;
                dvd <= mx_step0 + 32'd1; rquo <= '0; rmod <= '0; dcnt <= '0;
                if (steps == 0) begin busy <= 1'b0; done_flag <= 1'b1; end
                else cst <= REF != 0 ? C_DIV : C_LAUNCH;
            end
            C_DIV: begin
                logic [4:0] r2;
                r2 = {rmod, dvd[31]};
                dvd <= dvd << 1;
                if (r2 >= 5'(kk)) begin rmod <= 4'(r2 - 5'(kk)); rquo <= {rquo[30:0], 1'b1}; end
                else begin rmod <= 4'(r2); rquo <= {rquo[30:0], 1'b0}; end
                dcnt <= dcnt + 1'b1;
                if (dcnt == 5'd31) cst <= C_LAUNCH;
            end
            C_LAUNCH: begin
                cu_start <= 1'b1; finished <= '0; cst <= C_WAIT;
            end
            C_WAIT: begin
                finished <= finished | cu_done;
                if (&(finished | cu_done) && !cu_start) begin
                    step <= step + 1; par <= !par;
                    // the step barrier: sigma_dec <- sigma_enc, and on a
                    // refresh step sigma_enc <- sigma_new; the next step's t
                    bdec <= benc;
                    if (rmod == 4'd0) begin benc <= bnew; bnew <= 2'd3 - benc - bnew; end
                    else bnew <= benc == 2'd2 ? 2'd0 : benc + 2'd1;
                    if (rmod == kk - 4'd1) begin rmod <= '0; rquo <= rquo + 1; end
                    else rmod <= rmod + 1'b1;
                    if (step + 1 == steps) begin
                        cst <= C_IDLE; busy <= 1'b0; done_flag <= 1'b1;
                    end else
                        cst <= C_LAUNCH;
                end
            end
            default: cst <= C_IDLE;
            endcase
        end
    end

    // ------------------------------------------------------------ tile reference: slabs and host access
    // rows of tiles of each slab: the first (lattice) and how many
    always_ff @(posedge clk) begin
        logic [15:0] acc;
        acc = '0;
        for (int k = 0; k < NCU; k++) begin
            trow0[k] <= acc >> $clog2(RB);
            ntr[k] <= (nloc[k] + 16'(RB - 1)) >> $clog2(RB);
            acc = acc + nloc[k];
        end
        for (int k = 0; k < NCU; k++)
            sig_own[k] <= 16'(sig_ty) >= trow0[k] && 16'(sig_ty) < trow0[k] + ntr[k];
        sig_hold <= '0;
        for (int k = 0; k < NCU; k++) if (sig_own[k]) sig_hold <= sig_hrd[k];
    end

    // ------------------------------------------------------------ units and port crossing
    for (genvar k = 0; k < NCU; k++) begin : g_cu
        // local registered copies of everything broadcast to the unit, so
        // that each unit can sit in its own SLR (no high-fanout nets)
        (* keep = "true" *) logic l_start, l_par;
        logic [31:0] l_om, l_cs;
        logic [2:0][31:0] l_halfF, l_Fc;
        logic [Q-1:0][31:0] l_cF;
        logic [15:0] l_nx, l_ny, l_nloc;
        (* keep = "true" *) logic [AW-1:0] l_src, l_dst, l_hlo, l_hhi;
        logic [5:0] l_E;
        logic [8:0][19:0] l_mwk1;
        logic [47:0] l_Fx18, l_Fy18;
        logic [31:0] l_cbase;
        (* keep = "true" *) logic [31:0] l_step;
        // the run's constants (written by the host before a start) go
        // through two registers, so that the copy can be placed half way
        localparam int CFGW = 32 * 2 + 32 * 6 + 32 * Q + 16 * 3 + 6 + 9 * 20 + 48 * 2 + 32;
        (* keep = "true" *) logic [CFGW-1:0] l_cfg_m, l_cfg;
        assign {l_om, l_cs, l_halfF, l_Fc, l_cF, l_nx, l_ny, l_nloc, l_E, l_mwk1, l_Fx18, l_Fy18, l_cbase} = l_cfg;
        (* keep = "true" *) logic l_pk_we, l_pk_buf;
        (* keep = "true" *) logic [15:0] l_pk_row, l_pk_wd, l_hlo_len, l_hhi_len;
        localparam int KM = (k + NCU - 1) % NCU, KP = (k + 1) % NCU;
        always_ff @(posedge clk) begin
            l_start <= cu_start; l_par <= par;
            l_cfg_m <= {om, cs, halfF, Fc, cF, nx[15:0], ny[15:0], nloc[k], mx_E, mx_mwk1,
                        mx_Fx18[47:0], mx_Fy18[47:0], mx_cbase[k]};
            l_cfg <= l_cfg_m;
            l_src <= par ? base_b[k] : base_a[k];
            l_dst <= par ? base_a[k] : base_b[k];
            l_hlo <= par ? halo_b_lo[k] : halo_a_lo[k];
            l_hhi <= par ? halo_b_hi[k] : halo_a_hi[k];
            l_step <= mx_step0 + step + 32'd1;
            l_pk_we <= pk_we && pk_sel[31:24] == 8'(k);
            l_pk_buf <= pk_sel[16]; l_pk_row <= pk_sel[15:0]; l_pk_wd <= pk_wd;
            // halo rows: the last row of the unit before, the first of the next
            l_hlo_len <= pk_last[KM][par]; l_hhi_len <= pk_first[KP][par];
            pk_hq_l[k] <= pk_hq[k];
        end
        // tile reference: run constants, roles, host access, halo link (from
        // the last row of tiles of the unit before, the first of the one after)
        logic [1:0] l_mode, l_bdec, l_benc, l_bnew;
        logic l_refresh;
        logic [31:0] l_rquo;
        logic [15:0] l_trow0;
        logic l_h_own, l_h_lo, l_h_hi, l_h_tab;
        logic [RTYW+RTXW-1:0] l_h_a;
        logic [8:0][19:0] l_h_wd;
        logic l_lo_we, l_hi_we;
        logic [RTXW-1:0] l_lo_tx, l_hi_tx;
        logic [1:0] l_lo_bank, l_hi_bank;
        logic [8:0][19:0] l_lo_d, l_hi_d;
        always_ff @(posedge clk) begin
            l_mode <= ref_mode; l_bdec <= bdec; l_benc <= benc; l_bnew <= bnew;
            l_refresh <= rmod == 4'd0; l_rquo <= rquo; l_trow0 <= trow0[k];
            l_h_own <= sig_commit && sig_own[k];
            l_h_hi  <= sig_commit && 16'(sig_ty) == trow0[KP];
            l_h_lo  <= sig_commit && 16'(sig_ty) == trow0[KM] + ntr[KM] - 16'd1;
            l_h_tab <= sig_tab;
            l_h_a   <= {RTYW'(16'(sig_ty) - trow0[k]), RTXW'(sig_tx)};
            l_h_wd  <= sig_wbuf;
            l_lo_we <= lk_last[KM]; l_lo_tx <= lk_tx[KM]; l_lo_bank <= lk_bank[KM]; l_lo_d <= lk_d[KM];
            l_hi_we <= lk_first[KP]; l_hi_tx <= lk_tx[KP]; l_hi_bank <= lk_bank[KP]; l_hi_d <= lk_d[KP];
        end
        logic l_done, l_busy;
        always_ff @(posedge clk) cu_done[k] <= rst ? 1'b0 : l_done;
        assign cu_busy[k] = l_busy;

        // unit side, one set of channels per lane
        logic [NL-1:0][AW-1:0] ar_a, aw_a; logic [NL-1:0][7:0] ar_l, aw_l;
        logic [NL-1:0] ar_v, ar_r, r_l, r_v, r_r, aw_v, aw_r, w_l, w_v, w_r, b_v, b_r;
        logic [NL-1:0][DW-1:0] r_d, w_d;
        // the port parity seen by the slices (data in a slice was issued in
        // the current step: the parity changes only between steps, with the
        // unit idle and every slice empty)
        logic rp, wp;
        assign rp = l_par;
        assign wp = !l_par;

        lbm_cu #(.MX(MX), .PACK(PACK), .DW(DW), .AW(AW), .MAX_NX(MAX_NX), .MAX_NY(MAX_NY), .PB_STYLE(PB_STYLE),
                 .LANE_STRIDE(LANE_STRIDE), .MAXBEATS(MAXBEATS), .IN_RECS(4 * MAXBEATS),
                 .REF(REF), .RB_TILE(RB)) u_cu (
            .clk, .rst, .start(l_start),
            .src_base(l_src), .dst_base(l_dst), .halo_lo(l_hlo), .halo_hi(l_hhi),
            .nx(l_nx), .ny(l_ny), .nloc(l_nloc),
            .busy(l_busy), .done(l_done),
            .om(l_om), .cs(l_cs), .halfF(l_halfF), .Fc(l_Fc), .cF(l_cF),
            .mx_E(l_E), .mx_mwk1(l_mwk1), .mx_Fx18(l_Fx18), .mx_Fy18(l_Fy18),
            .mx_step(l_step), .mx_cbase(l_cbase), .mx_err(mx_errs[k]),
            .pk_sbuf(l_par), .pk_hlo_len(l_hlo_len), .pk_hhi_len(l_hhi_len),
            .pk_hwe(l_pk_we), .pk_hbuf(l_pk_buf), .pk_hrow(l_pk_row), .pk_hdata(l_pk_wd),
            .pk_hq(pk_hq[k]), .pk_first(pk_first[k]), .pk_last(pk_last[k]),
            .ref_mode(l_mode), .ref_refresh(l_refresh), .ref_rquo(l_rquo), .ref_trow0(l_trow0),
            .ref_bdec(l_bdec), .ref_benc(l_benc), .ref_bnew(l_bnew), .ref_err(ref_errs[k]),
            .ref_lk_first(lk_first[k]), .ref_lk_last(lk_last[k]), .ref_lk_tx(lk_tx[k]),
            .ref_lk_bank(lk_bank[k]), .ref_lk_d(lk_d[k]),
            .ref_lo_we(l_lo_we), .ref_hi_we(l_hi_we), .ref_lo_tx(l_lo_tx), .ref_hi_tx(l_hi_tx),
            .ref_lo_bank(l_lo_bank), .ref_hi_bank(l_hi_bank), .ref_lo_d(l_lo_d), .ref_hi_d(l_hi_d),
            .ref_h_own(l_h_own), .ref_h_lo(l_h_lo), .ref_h_hi(l_h_hi), .ref_h_tab(l_h_tab),
            .ref_h_a(l_h_a), .ref_h_wd(l_h_wd), .ref_h_rd(sig_hrd[k]),
            .m_araddr(ar_a), .m_arlen(ar_l), .m_arvalid(ar_v), .m_arready(ar_r),
            .m_rdata(r_d), .m_rlast(r_l), .m_rvalid(r_v), .m_rready(r_r),
            .m_awaddr(aw_a), .m_awlen(aw_l), .m_awvalid(aw_v), .m_awready(aw_r),
            .m_wdata(w_d), .m_wlast(w_l), .m_wvalid(w_v), .m_wready(w_r),
            .m_bvalid(b_v), .m_bready(b_r));

        for (genvar j = 0; j < NL; j++) begin : g_lane
            // port side, after the slices
            logic [AW-1:0] pr_a; logic [7:0] pr_l; logic pr_v, pr_r;
            logic [DW-1:0] pd_d; logic pd_l, pd_v, pd_r;
            logic [AW-1:0] pw_a; logic [7:0] pw_l; logic pw_v, pw_r;
            logic [DW-1:0] pwd_d; logic pwd_l, pwd_v, pwd_r, pb_v, pb_r;
            // lane j of buffer A on port PA, of buffer B on port PB
            localparam int PA = 2 * NL * k + j, PB = PA + NL;

            reg_slice #(.W(AW + 8), .S(SLICE)) u_sar (.clk, .rst,
                .s_data({ar_a[j], ar_l[j]}), .s_valid(ar_v[j]), .s_ready(ar_r[j]),
                .m_data({pr_a, pr_l}), .m_valid(pr_v), .m_ready(pr_r));
            reg_slice #(.W(DW + 1), .S(SLICE)) u_sr (.clk, .rst,
                .s_data({pd_d, pd_l}), .s_valid(pd_v), .s_ready(pd_r),
                .m_data({r_d[j], r_l[j]}), .m_valid(r_v[j]), .m_ready(r_r[j]));
            reg_slice #(.W(AW + 8), .S(SLICE)) u_saw (.clk, .rst,
                .s_data({aw_a[j], aw_l[j]}), .s_valid(aw_v[j]), .s_ready(aw_r[j]),
                .m_data({pw_a, pw_l}), .m_valid(pw_v), .m_ready(pw_r));
            reg_slice #(.W(DW + 1), .S(SLICE)) u_sw (.clk, .rst,
                .s_data({w_d[j], w_l[j]}), .s_valid(w_v[j]), .s_ready(w_r[j]),
                .m_data({pwd_d, pwd_l}), .m_valid(pwd_v), .m_ready(pwd_r));
            reg_slice #(.W(1), .S(SLICE)) u_sb (.clk, .rst,
                .s_data(1'b0), .s_valid(pb_v), .s_ready(pb_r),
                .m_data(), .m_valid(b_v[j]), .m_ready(b_r[j]));

            // the read port (PA when rp = 0, PB when 1) carries the reads, the
            // other one the writes; the other channels of each port are idle
            for (genvar s = 0; s < 2; s++) begin : g_port
                localparam int P = s == 0 ? PA : PB;
                logic is_r;
                assign is_r = s == int'(rp);
                assign m_araddr[P]  = pr_a;  assign m_arlen[P] = pr_l;
                assign m_arvalid[P] = is_r && pr_v;
                assign m_rready[P]  = is_r ? pd_r : 1'b1;
                assign m_awaddr[P]  = pw_a;  assign m_awlen[P] = pw_l;
                assign m_awvalid[P] = !is_r && pw_v;
                assign m_wdata[P]   = pwd_d; assign m_wlast[P] = pwd_l;
                assign m_wvalid[P]  = !is_r && pwd_v;
                assign m_bready[P]  = is_r ? 1'b1 : pb_r;
            end
            assign pr_r  = rp ? m_arready[PB] : m_arready[PA];
            assign pd_d  = rp ? m_rdata[PB]   : m_rdata[PA];
            assign pd_l  = rp ? m_rlast[PB]   : m_rlast[PA];
            assign pd_v  = rp ? m_rvalid[PB]  : m_rvalid[PA];
            assign pw_r  = wp ? m_awready[PB] : m_awready[PA];
            assign pwd_r = wp ? m_wready[PB]  : m_wready[PA];
            assign pb_v  = wp ? m_bvalid[PB]  : m_bvalid[PA];
        end
    end
endmodule
