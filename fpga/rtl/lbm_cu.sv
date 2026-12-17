// One LBM compute unit, for the lattice of the generated package
// lbm_lat_pkg (D2Q9 or D3Q19) and datapath lbm_dp. One start = one pass =
// one time step of the unit's slab; the steps, the barrier between them and
// the swap of the buffers belong to the controller (lbm_top).
//
// Slab: the unit owns nloc consecutive units of the slowest axis (rows in
// 2D, planes in 3D), stored contiguously from src_base/dst_base. A pass
// reads them with a halo: first the unit at halo_lo (the neighbour's last
// row/plane, or its own last one when the slab is periodic), then its own
// nloc, then the unit at halo_hi. Within a plane (3D) the rows are periodic
// (ny-1, 0..ny-1, 0), within a row the cells (nx-1, 0..nx-1, 0). Every cell
// is then seen with its 3x3(x3) neighbourhood in a window: two plane delay
// lines give the records of the two previous planes at the same (x, y), and
// each of the (three) plane streams has a 3x3 window fed by two line delay
// lines. The datapath takes one cell per cycle and never stalls: a cell
// enters only with a credit, i.e. a free place in the output FIFO.
//
// Memory: one record per cell, x fastest, RB = RECW/DW beats, split in RB
// lanes: beat j of every record lives in lane j, at lane base + cell * DW/8,
// and lane j starts LANE_STRIDE bytes after lane 0 (one HBM pseudo-channel
// per lane). The unit has RB read-only and RB write-only AXI4 masters, one
// per lane; the lanes issue the same bursts, a record is taken when every
// lane has its beat, and every lane writes its beat of each result.
// src_base, dst_base, halo_lo and halo_hi are lane-0 addresses. Population
// q in bits [q*SW +: SW], solid flag in bit Q*SW. A solid cell holds the
// moving-wall term of each direction in the population slots and passes
// through unchanged. Bursts are in beats (at most MAXBEATS, never across a
// 4 KB boundary).
//
// PACK = 1 (MX = 1, one lane): each row is a
// bit stream of its cells (fluid: 4-bit tag w - 4 and nine w-bit k_q; solid:
// tag 15 and the 2-bit wall id), in a region of RB = ceil(166 nx / 256)
// beats. A row is read once, only the beats it uses (its length from the
// row length table, or pk_hlo_len / pk_hhi_len for the halo rows); the
// unpacker takes one cell a cycle from the beats into a two-row buffer, and
// the row is replayed as nx-1, 0..nx-1, 0 into the window. The packer appends
// each result to a 256-bit beat, flushes the last beat of a row and gives the
// row length to the write side, which writes the row's beats and the length
// in the table of the destination buffer. The table (two buffers x MAX_NY
// rows) is the unit's own; the lengths of its first and last rows of each
// buffer go to the neighbours for their halos (lbm_top).
//
// PACK = 1 with MX = 0 (D2Q9 FP32): dense
// rows of fixed-width cells, PW = Q*SW + 1 = 289 bits (the record's nine
// FP32 words and the solid flag), in regions of ceil(289 nx / 256) beats,
// with the same length table, row buffer and replay as above. A cell spans
// two or three beats; the unpacker holds three. The packer can emit up to
// three beats for one cell, so the issue of cells is paced by a token
// bucket (256 bits a cycle, PW per cell plus the padding of the row's last
// beat at its last cell): the beats made never run more than a few ahead of
// the one beat a cycle that leaves for the output FIFO.
//
// REF = 1 (MX = 1 and PACK = 1 only): the
// tile reference (lbm_ref). The stored integers are residuals n_q = k_q -
// sig_q of the cell's tile. The unpacker adds sigma_dec of the record's tile
// to the decoded n (the halo rows with the neighbours' sigma, from the halo
// tables) before the row buffer, so the window and the datapath see the full
// k as before; the encoder subtracts sigma_enc (lbm_mx_dp REF = 1); the
// stored cells feed the tile sums and, on refresh steps, the sigma unit. The
// pass ends when lbm_ref is idle. ref_kerr (sticky until reset): a decoded k
// outside 18 bits. With REF = 0 the logic is unchanged.
module lbm_cu
    import lbm_lat_pkg::*;
#(
    parameter int MX       = 0,       // 1: cell-block storage of CCS (D2Q9 shifted)
    parameter int PACK     = 0,       // 1: packed rows (MX = 1; dense FP32 rows with MX = 0)
    parameter int DW       = 256,     // AXI data width (RECW is a multiple)
    parameter int AW       = 40,      // AXI address width
    parameter int MAX_NX   = 1024,    // longest row
    parameter int MAX_NY   = 1024,    // most rows (3D: plane buffer length)
    parameter int MAXBEATS = 16,      // beats per burst
    parameter int IN_RECS  = 64,      // input record FIFO
    parameter int OUT_RECS = 1 << $clog2(DP_LATENCY + (MX != 0 ? 48 : 0) + 64), // output record FIFO (> datapath latency)
    parameter int MAX_OUT_AW = 8,     // outstanding write bursts
    parameter string LB_STYLE = "block",
    parameter string PB_STYLE = "ultra",
    parameter int    LB_RL    = 2,       // line buffer RAM read latency
    parameter int    PB_RL    = 4,       // plane buffer RAM read latency (URAM cascade)
    parameter longint LANE_STRIDE = 64'd1 << 28,  // bytes between lanes (HBM pseudo-channel)
    parameter int    REF      = 0,       // 1: tile reference (MX = 1, PACK = 1)
    parameter int    RB_TILE  = 4,       // B, tile side (REF = 1)
    localparam int   RTXW     = $clog2(MAX_NX / RB_TILE) > 0 ? $clog2(MAX_NX / RB_TILE) : 1,
    localparam int   RTYW     = $clog2((MAX_NY + RB_TILE - 1) / RB_TILE) > 0 ? $clog2((MAX_NY + RB_TILE - 1) / RB_TILE) : 1,
    localparam int   RTW      = RTXW + RTYW,
    localparam int   MRECW    = MX != 0 ? 256 : RECW,  // record bits in memory and in the window
    localparam int   NL       = PACK != 0 ? 1 : MRECW / DW, // lanes (beats per record unless packed)
    localparam int   LW       = MRECW / NL,  // record bits per lane in the input FIFO
    localparam int   PW       = MX != 0 ? 166 : Q * SW + 1  // packed cell bits, at most
) (
    input  logic                 clk,
    input  logic                 rst,
    // control (stable from start to done)
    input  logic                 start,
    input  logic [AW-1:0]        src_base,   // own slab in the source buffer
    input  logic [AW-1:0]        dst_base,   // own slab in the destination buffer
    input  logic [AW-1:0]        halo_lo,    // row/plane before the slab (source)
    input  logic [AW-1:0]        halo_hi,    // row/plane after the slab (source)
    input  logic [15:0]          nx, ny,     // ny: rows of a plane (3D only)
    input  logic [15:0]          nloc,       // rows (2D) or planes (3D) of the slab
    output logic                 busy,
    output logic                 done,       // pulse at the end of the pass
    // constants (compute format, from the host)
    input  logic [31:0]          om, cs,
    input  logic [2:0][31:0]     halfF, Fc,    // components 0..D-1 used
    input  logic [Q-1:0][31:0]   cF,
    // storage mx (MX = 1)
    input  logic [5:0]           mx_E,
    input  logic [8:0][19:0]     mx_mwk1,
    input  logic [47:0]          mx_Fx18, mx_Fy18,
    input  logic [31:0]          mx_step,    // number of the step of this pass (1 = first)
    input  logic [31:0]          mx_cbase,   // lattice index of the slab's first cell
    output logic                 mx_err,
    // packed rows (PACK = 1): the row length table (beats per row)
    input  logic                 pk_sbuf,    // buffer read in this pass (0 = A); !pk_sbuf is written
    input  logic [15:0]          pk_hlo_len, pk_hhi_len,  // beats of the halo rows
    input  logic                 pk_hwe,     // host write of table[pk_hbuf][pk_hrow] (unit idle)
    input  logic                 pk_hbuf,
    input  logic [15:0]          pk_hrow, pk_hdata,
    output logic [15:0]          pk_hq,      // table[pk_hbuf][pk_hrow] (unit idle, a few cycles after)
    output logic [1:0][15:0]     pk_first, pk_last,   // first and last row of the slab, per buffer
    // tile reference (REF = 1; lbm_ref)
    input  logic [1:0]           ref_mode,
    input  logic                 ref_refresh,
    input  logic [31:0]          ref_rquo,
    input  logic [15:0]          ref_trow0,
    input  logic [1:0]           ref_bdec, ref_benc, ref_bnew,
    output logic                 ref_err,
    output logic                 ref_lk_first, ref_lk_last,
    output logic [RTXW-1:0]      ref_lk_tx,
    output logic [1:0]           ref_lk_bank,
    output logic [8:0][19:0]     ref_lk_d,
    input  logic                 ref_lo_we, ref_hi_we,
    input  logic [RTXW-1:0]      ref_lo_tx, ref_hi_tx,
    input  logic [1:0]           ref_lo_bank, ref_hi_bank,
    input  logic [8:0][19:0]     ref_lo_d, ref_hi_d,
    input  logic                 ref_h_own, ref_h_lo, ref_h_hi, ref_h_tab,
    input  logic [RTW-1:0]       ref_h_a,
    input  logic [8:0][19:0]     ref_h_wd,
    output logic [8:0][19:0]     ref_h_rd,
    // AXI4 read masters, one per lane
    output logic [NL-1:0][AW-1:0] m_araddr,
    output logic [NL-1:0][7:0]    m_arlen,
    output logic [NL-1:0]         m_arvalid,
    input  logic [NL-1:0]         m_arready,
    input  logic [NL-1:0][DW-1:0] m_rdata,
    input  logic [NL-1:0]         m_rlast,
    input  logic [NL-1:0]         m_rvalid,
    output logic [NL-1:0]         m_rready,
    // AXI4 write masters, one per lane
    output logic [NL-1:0][AW-1:0] m_awaddr,
    output logic [NL-1:0][7:0]    m_awlen,
    output logic [NL-1:0]         m_awvalid,
    input  logic [NL-1:0]         m_awready,
    output logic [NL-1:0][DW-1:0] m_wdata,
    output logic [NL-1:0]         m_wlast,
    output logic [NL-1:0]         m_wvalid,
    input  logic [NL-1:0]         m_wready,
    input  logic [NL-1:0]         m_bvalid,
    output logic [NL-1:0]         m_bready
);
    localparam int RB   = MRECW / DW;       // beats per record
    localparam int BB   = DW / 8;           // bytes per beat
    localparam int RBY  = BB;               // bytes per record in one lane
    localparam int AFD  = 4;                // address FIFO per lane
    localparam int LBD  = MAX_NX + 2;
    localparam int LBW  = $clog2(LBD);
    localparam int PBD  = (MAX_NX + 2) * (MAX_NY + 2);
    localparam int PBW  = $clog2(PBD);
    localparam int NP   = D == 3 ? 3 : 1;   // planes in the window
    localparam int BCW  = 16;               // beat counters
    typedef logic [MRECW-1:0] rec_t;

    // burst length in beats from addr, at most left, MAXBEATS and the 4 KB page
    function automatic logic [BCW-1:0] burst_beats(logic [AW-1:0] addr, logic [31:0] left);
        logic [31:0] page;
        logic [31:0] b;
        page = (4096 - 32'(addr[11:0])) / BB;
        b = left < 32'(MAXBEATS) ? left : 32'(MAXBEATS);
        b = b < page ? b : page;
        return BCW'(b);
    endfunction

    // ------------------------------------------------------------ control
    logic pass_start, pass_done;
    logic [31:0] ncells, ncells_p;
    logic [AW-1:0] src, dst;
    // cells of the slab, from inputs that are static during a run (two
    // registered multiplications, ready long before a start)
    always_ff @(posedge clk) begin
        ncells_p <= 32'(nloc) * 32'(D == 3 ? ny : 16'd1);
        ncells   <= ncells_p * 32'(nx);
    end
    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0; done <= 1'b0; pass_start <= 1'b0;
        end else begin
            done <= 1'b0;
            pass_start <= start && !busy;
            if (start && !busy) begin
                busy <= 1'b1;
                src <= src_base; dst <= dst_base;
            end
            if (pass_done) begin busy <= 1'b0; done <= 1'b1; end
        end
    end

    // ------------------------------------------------------------ read addresses
    // outer index po = 0..nloc+1: halo_lo, the nloc own rows/planes, halo_hi.
    // 3D: in a plane the padded row pr = 0..ny+1 reads row (pr - 1) mod ny.
    // A row is read as three segments: cell nx-1, cells 0..nx-1, cell 0; a
    // segment is a byte range read in bursts of beats.
    logic          rd_act;
    logic [15:0]   po, pr, ry;
    logic [AW-1:0] obase;               // start of the current row/plane
    logic [31:0]   unit_bytes;          // bytes of a row (2D) or plane (3D)
    logic [1:0]    seg;
    logic [1:0]    seg_load;            // 3..1: address of the next segment, 0: bursts
    logic [31:0]   rowoff, ridx;
    logic [AW-1:0] raddr;               // next beat address
    logic [31:0]   rleft;               // beats left in the segment
    logic [BCW-1:0] rburst;             // next burst, valid when rb_ok
    logic          rb_ok;
    logic [BCW-1:0] rd_space;           // beats of room left in the read path
    logic [15:0]   seg_x, seg_cells;
    logic          in_pop;
    logic          ar_push;            // a burst to every lane's address FIFO
    logic [NL-1:0] arf_full;
    // PACK: row stride, row length table, row lengths to the unpacker
    logic [31:0]   rowb;               // bytes of a row region (RB beats)
    logic [15:0]   tq;                 // table read (registered)
    logic [15:0]   plen;               // beats of the row po
    logic          rl_push, rl_full;
    logic          bq_pop;             // a beat leaves the read path
    logic          tw_v;               // write side: a row is complete
    logic [15:0]   tw_row, tw_len;

    assign ar_push = rd_act && seg_load == 2'd0 && rb_ok && rd_space >= rburst && !(|arf_full);
    for (genvar j = 0; j < NL; j++) begin : g_arf
        logic e;
        sync_fifo #(.W(AW + 8), .DEPTH(AFD)) u_arf (
            .clk, .rst(rst || pass_start), .push(ar_push),
            .din({raddr + AW'(64'(j) * LANE_STRIDE), 8'(rburst - 1)}),
            .pop(m_arvalid[j] && m_arready[j]), .dout({m_araddr[j], m_arlen[j]}),
            .empty(e), .full(arf_full[j]), .count());
        assign m_arvalid[j] = !e;
    end

    if (PACK == 0) begin : g_ra3
        always_comb begin
            case (seg)
            2'd0:    begin seg_x = nx - 1; seg_cells = 16'd1; end
            2'd1:    begin seg_x = '0;     seg_cells = nx;    end
            default: begin seg_x = '0;     seg_cells = 16'd1; end
            endcase
        end

        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                rd_act <= pass_start; seg_load <= 2'd3; rb_ok <= 1'b0;
                po <= '0; obase <= halo_lo;
                pr <= '0; ry <= ny - 1; seg <= 2'd0;
                unit_bytes <= 32'(nx) * 32'(D == 3 ? ny : 16'd1) * RBY;
            end else if (seg_load != 2'd0) begin
                // segment address obase + (y * nx + x) * record bytes, one step a cycle
                case (seg_load)
                2'd3: rowoff <= D == 3 ? 32'(ry) * 32'(nx) : 32'd0;
                2'd2: begin ridx <= rowoff + 32'(seg_x); rleft <= 32'(seg_cells); end
                default: raddr <= obase + AW'(ridx * RBY);
                endcase
                seg_load <= seg_load - 1'b1;
            end else if (!rb_ok) begin
                rburst <= burst_beats(raddr, rleft);
                rb_ok  <= 1'b1;
            end else if (ar_push) begin
                raddr <= raddr + AW'(32'(rburst) * BB);
                rleft <= rleft - 32'(rburst);
                rb_ok <= 1'b0;
                if (rleft == 32'(rburst)) begin
                    seg_load <= 2'd3;
                    if (seg != 2'd2)
                        seg <= seg + 1;
                    else begin
                        seg <= 2'd0;
                        if (D == 3 && pr != ny + 1) begin
                            pr <= pr + 1;
                            ry <= (pr == 16'(0)) ? 16'd0 : (ry == ny - 1 ? 16'd0 : ry + 1);
                        end else begin
                            // end of an outer row/plane
                            pr <= '0; ry <= ny - 1;
                            if (po == nloc + 1) rd_act <= 1'b0;
                            po <= po + 1;
                            obase <= po == nloc       ? halo_hi :
                                     po == 16'(0)     ? src :
                                     obase + AW'(unit_bytes);
                        end
                    end
                end
            end
        end
    end else begin : g_rap
        // one segment per row: the row's beats from the start of its region
        always_ff @(posedge clk) rowb <= ((32'(nx) * 32'(PW) + 32'd255) >> 8) * BB;
        assign plen = po == 16'(0) ? pk_hlo_len : po == nloc + 1 ? pk_hhi_len : tq;
        assign rl_push = rd_act && seg_load == 2'd1 && !rl_full;
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                rd_act <= pass_start; seg_load <= 2'd3; rb_ok <= 1'b0;
                po <= '0; obase <= halo_lo;
            end else if (seg_load != 2'd0) begin
                // 3: table address po - 1, 2: table read, 1: length
                if (seg_load != 2'd1) seg_load <= seg_load - 1'b1;
                else if (!rl_full) begin
                    raddr <= obase; rleft <= 32'(plen); seg_load <= 2'd0;
                end
            end else if (!rb_ok) begin
                rburst <= burst_beats(raddr, rleft);
                rb_ok  <= 1'b1;
            end else if (ar_push) begin
                raddr <= raddr + AW'(32'(rburst) * BB);
                rleft <= rleft - 32'(rburst);
                rb_ok <= 1'b0;
                if (rleft == 32'(rburst)) begin
                    seg_load <= 2'd3;
                    if (po == nloc + 1) rd_act <= 1'b0;
                    po <= po + 1;
                    obase <= po == nloc   ? halo_hi :
                             po == 16'(0) ? src :
                             obase + AW'(rowb);
                end
            end
        end
    end

    // room in the read path: requested records and the lane FIFOs share
    // IN_RECS records (a burst of b beats per lane is b records)
    always_ff @(posedge clk) begin
        if (rst) rd_space <= BCW'(IN_RECS);
        else rd_space <= rd_space - (ar_push ? rburst : '0) + BCW'(PACK != 0 ? bq_pop : in_pop);
    end

    // tile reference: decode read (the unpacker) and its 18-bit check
    logic           dec_re;
    logic [1:0]     dec_sel;
    logic [RTW-1:0] dec_a;
    logic [8:0][19:0] dec_sig;
    logic           ref_kerr;
    logic           ref_busy;

    // ------------------------------------------------------------ read data -> records
    rec_t in_dout;
    logic [NL-1:0] lin_hv, lin_hv2;
    logic in_hv, in_hv2;
    assign m_rready = '1;     // space reserved when the burst was requested
    // mx: records unpacked on the way in (k_q in [18q +: 18], solid flag in
    // bit 162, wall id of a solid cell in [1:0]); two cycles, the space was
    // reserved when the burst was requested
    logic [NL-1:0] in_push;
    logic [NL-1:0][LW-1:0] in_din;
    if (PACK != 0 && MX == 0) begin : g_pkfix
        // dense FP32 rows: fixed cell width PW, up to three beats held
        localparam int XW = $clog2(MAX_NX);
        logic bq_hv;
        logic [DW-1:0] bq_d;
        pf_fifo #(.W(DW), .DEPTH(IN_RECS), .RL(2), .STYLE("block")) u_bq (
            .clk, .rst, .push(m_rvalid[0]), .din(m_rdata[0]), .pop(bq_pop),
            .dout(bq_d), .head_valid(bq_hv), .head_valid2(), .count(), .full());
        logic rl_e, rl_pop, rf_e, rf_pop, rl_qv;
        logic [15:0] rl_d, rf_d;
        sync_fifo #(.W(16), .DEPTH(32)) u_rl (
            .clk, .rst(rst || pass_start), .push(rl_push), .din(plen), .pop(rf_pop),
            .dout(rf_d), .empty(rf_e), .full(rl_full), .count());
        assign rf_pop = !rf_e && (!rl_qv || rl_pop);
        always_ff @(posedge clk) begin
            if (rst || pass_start) rl_qv <= 1'b0;
            else if (rf_pop) begin rl_qv <= 1'b1; rl_d <= rf_d; end
            else if (rl_pop) rl_qv <= 1'b0;
        end
        assign rl_e = !rl_qv;

        // U0: the next cell at bit off of hb[0], ending at e; it needs the
        // ceil(e/256) beats that hold it. It consumes floor(e/256) beats, or
        // all of them at the end of a row (the rest of the last one is
        // padding).
        logic [2:0][DW-1:0] hb;
        logic [1:0]  hn;
        logic [7:0]  off;
        logic [15:0] cx, rem, remx;
        logic        uh;
        logic [1:0]  ub_rows;
        logic [9:0]  e;
        logic [1:0]  need, c;
        logic        lastc, u_go, rp_end;
        always_comb begin
            e     = 10'(off) + 10'(PW);
            need  = e > 10'd512 ? 2'd3 : e > 10'd256 ? 2'd2 : 2'd1;
            remx  = cx == 16'(0) ? rl_d : rem;
            lastc = cx == nx - 1;
            u_go  = hn >= need && (cx != 16'(0) || (!rl_e && ub_rows != 2'd2));
            c     = lastc ? need : 2'(e >> 8);
        end
        assign rl_pop = u_go && cx == 16'(0);
        assign bq_pop = bq_hv && (hn != 2'd3 || (u_go && c != 2'd0));
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                hn <= '0; off <= '0; cx <= '0; rem <= '0; uh <= 1'b0; ub_rows <= '0;
            end else begin
                logic [2:0][DW-1:0] nb;
                logic [1:0] nn;
                nb = hb; nn = hn;
                if (u_go) begin
                    if (c == 2'd1) begin nb[0] = hb[1]; nb[1] = hb[2]; end
                    if (c == 2'd2) nb[0] = hb[2];
                    nn = hn - c;
                    off <= lastc ? 8'd0 : e[7:0];
                    cx  <= lastc ? 16'd0 : cx + 1;
                    rem <= remx - 16'(c);
                    if (lastc) uh <= !uh;
                end
                if (bq_pop) nb[nn] = bq_d;
                hb <= nb;
                hn <= nn + 2'(bq_pop);
                ub_rows <= ub_rows + 2'(rl_pop) - 2'(rp_end);
            end
        end

        // U1: the three beats and the offset; U2: the cell's PW bits
        logic v1, h1, l1, v2, h2, l2;
        logic [3*DW-1:0] w1;
        logic [7:0] o1;
        logic [15:0] x1, x2;
        logic [PW-1:0] cw2;
        always_ff @(posedge clk) begin
            v1 <= u_go && !(rst || pass_start); w1 <= hb; o1 <= off; x1 <= cx; h1 <= uh; l1 <= lastc;
            v2 <= v1; cw2 <= PW'(w1 >> o1); x2 <= x1; h2 <= h1; l2 <= l1;
        end

        // row buffer (two rows) and replay: nx-1, 0..nx-1, 0
        logic [PW-1:0] rbuf [2 * MAX_NX];
        logic [1:0]  ub_ready;
        logic        rp_act, rh, rp_iss, rv, rp_start;
        logic [15:0] rj, ri;
        logic [PW-1:0] rq;
        logic [$clog2(IN_RECS + 1):0] isp;
        assign rp_start = !rp_act && ub_ready != 2'd0;
        assign rp_iss   = rp_act && isp != '0;
        assign rp_end   = rp_iss && rj == nx + 1;
        assign ri       = rj == 16'(0) ? nx - 1 : rj == nx + 1 ? 16'd0 : rj - 1;
        always_ff @(posedge clk) begin
            if (v2) rbuf[{h2, x2[XW-1:0]}] <= cw2;
            rq <= rbuf[{rh, ri[XW-1:0]}];
            rv <= rp_iss && !(rst || pass_start);
            if (rst || pass_start) begin
                rp_act <= 1'b0; rh <= 1'b0; rj <= '0; ub_ready <= '0;
                isp <= ($clog2(IN_RECS + 1) + 1)'(IN_RECS);
            end else begin
                ub_ready <= ub_ready + 2'(v2 && l2) - 2'(rp_start);
                if (rp_start) begin rp_act <= 1'b1; rj <= '0; end
                else if (rp_iss) begin
                    rj <= rj + 1;
                    if (rj == nx + 1) begin rp_act <= 1'b0; rh <= !rh; end
                end
                isp <= isp - ($clog2(IN_RECS + 1) + 1)'(rp_iss) + ($clog2(IN_RECS + 1) + 1)'(in_pop);
            end
        end
        assign in_push[0] = rv;
        assign in_din[0]  = LW'(rq);
    end else if (PACK != 0) begin : g_pkunpack
        // beats in arrival order (space reserved with the burst, rd_space)
        localparam int XW = $clog2(MAX_NX);
        logic bq_hv;
        logic [DW-1:0] bq_d;
        pf_fifo #(.W(DW), .DEPTH(IN_RECS), .RL(2), .STYLE("block")) u_bq (
            .clk, .rst, .push(m_rvalid[0]), .din(m_rdata[0]), .pop(bq_pop),
            .dout(bq_d), .head_valid(bq_hv), .head_valid2(), .count(), .full());
        // beats of each row, in the order the rows are read
        // (the FIFO's head is copied to a register: rl_d feeds the head's
        // control, and the LUTRAM read is too slow for that)
        logic rl_e, rl_pop, rf_e, rf_pop, rl_qv;
        logic [15:0] rl_d, rf_d;
        sync_fifo #(.W(16), .DEPTH(32)) u_rl (
            .clk, .rst(rst || pass_start), .push(rl_push), .din(plen), .pop(rf_pop),
            .dout(rf_d), .empty(rf_e), .full(rl_full), .count());
        assign rf_pop = !rf_e && (!rl_qv || rl_pop);
        always_ff @(posedge clk) begin
            if (rst || pass_start) rl_qv <= 1'b0;
            else if (rf_pop) begin rl_qv <= 1'b1; rl_d <= rf_d; end
            else if (rl_pop) rl_qv <= 1'b0;
        end
        assign rl_e = !rl_qv;

        // U0: up to three beats at the head, the next cell at bit off of
        // hb[0]; its size from its tag. A cell needs hb[1] too unless hb[0]
        // is the last beat of its row. At the end of a row the rest of its
        // last beat is dropped.
        logic [2:0][DW-1:0] hb;
        logic [1:0]  hn;               // beats held
        logic [8:0]  off;
        logic [15:0] cx;               // cell of the row
        logic [15:0] rem;              // beats of the row from hb[0] on
        logic [15:0] urow;             // row of the pass: 0 halo_lo, 1..nloc own, nloc+1 halo_hi
        logic        uh;               // half of the row buffer written
        logic [1:0]  ub_rows;          // rows in the row buffer (being unpacked or replayed)
        logic [2*DW-1:0] hw;
        logic [3:0]  tag;
        logic [8:0]  sz, e;
        logic [15:0] remx;
        logic        lastc, u_go, rp_end;
        logic [1:0]  c;
        always_comb begin
            hw    = {hb[1], hb[0]};
            tag   = 4'(hw >> off);
            sz    = tag == 4'd15 ? 9'd6 : 9'd4 + 9'd9 * (9'(tag) + 9'd4);
            e     = off + sz;
            remx  = cx == 16'(0) ? rl_d : rem;
            lastc = cx == nx - 1;
            u_go  = hn != 2'd0 && (hn != 2'd1 || remx == 16'd1) &&
                    (cx != 16'(0) || (!rl_e && ub_rows != 2'd2));
            c     = lastc ? (e > 9'd256 ? 2'd2 : 2'd1) : (e >= 9'd256 ? 2'd1 : 2'd0);
        end
        assign rl_pop = u_go && cx == 16'(0);
        assign bq_pop = bq_hv && hn != 2'd3;
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                hn <= '0; off <= '0; cx <= '0; rem <= '0; uh <= 1'b0; ub_rows <= '0; urow <= '0;
            end else begin
                logic [2:0][DW-1:0] nb;
                logic [1:0] nn;
                nb = hb; nn = hn;
                if (u_go) begin
                    if (c == 2'd1) begin nb[0] = hb[1]; nb[1] = hb[2]; end
                    if (c == 2'd2) nb[0] = hb[2];
                    nn = hn - c;
                    off <= lastc ? 9'd0 : (e >= 9'd256 ? e - 9'd256 : e);
                    if (lastc) urow <= urow + 1;
                    cx  <= lastc ? 16'd0 : cx + 1;
                    rem <= remx - 16'(c);
                    if (lastc) uh <= !uh;
                end
                if (bq_pop) nb[nn] = bq_d;
                hb <= nb;
                hn <= nn + 2'(bq_pop);
                ub_rows <= ub_rows + 2'(rl_pop) - 2'(rp_end);
            end
        end

        // U1: the window and offset; U2: the cell's 166 bits; U3-U4: decoder
        logic v1, h1, l1, v2, h2, l2, v4, h4, l4, s4;
        logic [2*DW-1:0] w1;
        logic [8:0] o1;
        logic [15:0] x1, x2, x4, r1, r2;
        logic [165:0] cw2;
        logic [1:0] wid4;
        logic [161:0] k4;
        always_ff @(posedge clk) begin
            v1 <= u_go && !(rst || pass_start); w1 <= hw; o1 <= off; x1 <= cx; h1 <= uh; l1 <= lastc; r1 <= urow;
            v2 <= v1; cw2 <= 166'(w1 >> o1); x2 <= x1; h2 <= h1; l2 <= l1; r2 <= r1;
        end
        lbmx_dec u_dec (.clk, .in_word(cw2), .E(6'd0), .out_k(k4), .out_f());
        // the cell as it is written into the row buffer
        logic vW, hW, lW, sW;
        logic [15:0] xW;
        logic [1:0] widW;
        logic [161:0] kW;
        if (REF == 0) begin : g_dec0
            delay #(.W(1 + 1 + 2 + 16 + 1 + 1), .D(2)) u_d4 (.clk,
                .d({v2, cw2[3:0] == 4'd15, cw2[5:4], x2, h2, l2}), .q({v4, s4, wid4, x4, h4, l4}));
            assign {vW, sW, widW, xW, hW, lW, kW} = {v4, s4, wid4, x4, h4, l4, k4};
            assign dec_re = 1'b0; assign dec_sel = '0; assign dec_a = '0;
            assign ref_kerr = 1'b0;
        end else begin : g_dec1
            // U2: sigma_dec of the record's tile (lbm_ref, 3 cycles): the
            // halo rows from the halo tables, the own rows by their row of
            // tiles; U5: k = n + sigma; U6: into the row buffer
            logic v5, h5, l5, s5;
            logic [15:0] x5, ry2;
            logic [1:0] wid5;
            logic [161:0] k5;
            assign ry2     = r2 - 16'd1;
            assign dec_re  = v2;
            assign dec_sel = r2 == 16'd0 ? 2'd1 : r2 == nloc + 1 ? 2'd2 : 2'd0;
            assign dec_a   = {RTYW'(ry2 >> $clog2(RB_TILE)), RTXW'(x2 >> $clog2(RB_TILE))};
            delay #(.W(1 + 1 + 2 + 16 + 1 + 1), .D(3)) u_d5 (.clk,
                .d({v2, cw2[3:0] == 4'd15, cw2[5:4], x2, h2, l2}), .q({v5, s5, wid5, x5, h5, l5}));
            delay #(.W(162), .D(1)) u_dk5 (.clk, .d(k4), .q(k5));
            logic v6, h6, l6, s6;
            logic [15:0] x6;
            logic [1:0] wid6;
            logic [161:0] k6;
            always_ff @(posedge clk) begin
                logic signed [19:0] kf;
                logic bad;
                bad = 1'b0;
                for (int q = 0; q < 9; q++) begin
                    kf = 20'($signed(k5[q*18 +: 18])) + $signed(dec_sig[q]);
                    k6[q*18 +: 18] <= 18'(kf);
                    if (kf > 20'sd131071 || kf < -20'sd131072) bad = 1'b1;
                end
                v6 <= v5 && !(rst || pass_start); h6 <= h5; l6 <= l5; s6 <= s5; x6 <= x5; wid6 <= wid5;
                if (rst) ref_kerr <= 1'b0;
                else if (v5 && !s5 && bad) ref_kerr <= 1'b1;
            end
            assign {vW, sW, widW, xW, hW, lW, kW} = {v6, s6, wid6, x6, h6, l6, k6};
        end

        // row buffer (two rows) and replay: nx-1, 0..nx-1, 0
        logic [162:0] rbuf [2 * MAX_NX];
        logic [1:0]  ub_ready;         // rows written, replay not started
        logic        rp_act, rh, rp_iss, rv, rp_start;
        logic [15:0] rj, ri;
        logic [162:0] rq;
        logic [$clog2(IN_RECS + 1):0] isp;   // places left in the record FIFO
        assign rp_start = !rp_act && ub_ready != 2'd0;
        assign rp_iss   = rp_act && isp != '0;
        assign rp_end   = rp_iss && rj == nx + 1;
        assign ri       = rj == 16'(0) ? nx - 1 : rj == nx + 1 ? 16'd0 : rj - 1;
        always_ff @(posedge clk) begin
            if (vW) rbuf[{hW, xW[XW-1:0]}] <= sW ? {1'b1, 160'd0, widW} : {1'b0, kW};
            rq <= rbuf[{rh, ri[XW-1:0]}];
            rv <= rp_iss && !(rst || pass_start);
            if (rst || pass_start) begin
                rp_act <= 1'b0; rh <= 1'b0; rj <= '0; ub_ready <= '0;
                isp <= ($clog2(IN_RECS + 1) + 1)'(IN_RECS);
            end else begin
                ub_ready <= ub_ready + 2'(vW && lW) - 2'(rp_start);
                if (rp_start) begin rp_act <= 1'b1; rj <= '0; end
                else if (rp_iss) begin
                    rj <= rj + 1;
                    if (rj == nx + 1) begin rp_act <= 1'b0; rh <= !rh; end
                end
                isp <= isp - ($clog2(IN_RECS + 1) + 1)'(rp_iss) + ($clog2(IN_RECS + 1) + 1)'(in_pop);
            end
        end
        assign in_push[0] = rv;
        assign in_din[0]  = {93'd0, rq};
    end else if (MX != 0) begin : g_unpack
        logic [161:0] k;
        logic [2:0] sw2;
        logic v1, v2;
        logic [2:0] sw1;
        lbmx_dec u_dec (.clk, .in_word(m_rdata[0][165:0]), .E(6'd0), .out_k(k), .out_f());
        assign bq_pop = 1'b0;
        always_ff @(posedge clk) begin
            v1 <= m_rvalid[0]; v2 <= v1;
            sw1 <= {m_rdata[0][255], m_rdata[0][1:0]}; sw2 <= sw1;
        end
        assign in_push[0] = v2;
        assign in_din[0] = sw2[2] ? {93'd0, 1'b1, 160'd0, sw2[1:0]} : {94'd0, k};
    end else begin : g_nounpack
        assign bq_pop = 1'b0;
        assign in_push = m_rvalid;
        assign in_din = m_rdata;
    end
    for (genvar j = 0; j < NL; j++) begin : g_in
        pf_fifo #(.W(LW), .DEPTH(IN_RECS), .RL(2), .STYLE("block")) u_in (
            .clk, .rst, .push(in_push[j]), .din(in_din[j]), .pop(in_pop),
            .dout(in_dout[j*LW +: LW]), .head_valid(lin_hv[j]), .head_valid2(lin_hv2[j]),
            .count(), .full());
    end
    assign in_hv  = &lin_hv;
    assign in_hv2 = &lin_hv2;

    // ------------------------------------------------------------ window
    // ps[NP-1] is the incoming record (plane z), ps[1] and ps[0] the records
    // of planes z-1 and z-2 at the same (x, y), from two plane delay lines.
    // Each plane stream has a 3x3 window fed by two line delay lines. A
    // delay line is a FIFO pushed at every accepted record and popped with
    // it once it holds its length; the window advances only when every head
    // it needs is valid. The advance (acc) is a register, decided one cycle
    // ahead and conservatively (a FIFO popped in this cycle must hold two
    // entries, otherwise one; arrivals are not counted), because it enables
    // every window register and every FIFO of the unit.
    logic [$clog2(OUT_RECS+1)-1:0] credit;
    logic cr1, cr2;                    // at least one / two places for results
    logic [15:0] wp, wr, wc;           // padded plane / row / column of the next record
    rec_t ps   [NP];
    rec_t lb1_q [NP], lb2_q [NP];      // line delay heads (rows r-1, r-2)
    logic [NP-1:0] lb1_hv, lb2_hv, lb1_hv2, lb2_hv2;
    logic lines_ok;
    rec_t win  [NP][3][3];
    logic acc, issue, heads_ok;
    (* max_fanout = 64 *) logic acc_r;
    logic lp_n, pp_n;                  // lprimed / pprimed in the next cycle
    logic lprimed, pprimed;            // the line / plane delays hold their length
    logic cvalid;                      // window centre is an output cell
    logic [15:0] nxp, nyp;
    assign nxp = nx + 2;
    assign nyp = D == 3 ? ny + 2 : nloc + 2;   // rows before the plane counter wraps
    assign acc = acc_r;
    assign lp_n = lprimed || (acc && wc == nxp - 1);
    assign pp_n = pprimed || (acc && wc == nxp - 1 && wr == nyp - 1);
    always_ff @(posedge clk) begin
        if (rst || pass_start) acc_r <= 1'b0;
        else acc_r <= (acc ? in_hv2 : in_hv) && (issue ? cr2 : cr1) && heads_ok;
    end
    assign issue = acc && wr >= 2 && wc >= 2 && (D == 2 || wp >= 2);
    assign in_pop = acc;
    assign ps[NP-1] = in_dout;

    assign lines_ok = !lp_n || (acc && lprimed ? &lb1_hv2 && &lb2_hv2 : &lb1_hv && &lb2_hv);

    if (D == 3) begin : g_planes
        logic hv1, hv2, hv1b, hv2b;
        pf_fifo #(.W(MRECW), .DEPTH(PBD + 8), .RL(PB_RL), .STYLE(PB_STYLE)) u_pb1 (
            .clk, .rst(rst || pass_start), .push(acc), .din(ps[2]), .pop(acc && pprimed),
            .dout(ps[1]), .head_valid(hv1), .head_valid2(hv1b), .count(), .full());
        pf_fifo #(.W(MRECW), .DEPTH(PBD + 8), .RL(PB_RL), .STYLE(PB_STYLE)) u_pb2 (
            .clk, .rst(rst || pass_start), .push(acc), .din(ps[1]), .pop(acc && pprimed),
            .dout(ps[0]), .head_valid(hv2), .head_valid2(hv2b), .count(), .full());
        assign heads_ok = lines_ok && (!pp_n || (acc && pprimed ? hv1b && hv2b : hv1 && hv2));
    end else begin : g_noplanes
        assign heads_ok = lines_ok;
    end

    for (genvar k = 0; k < NP; k++) begin : g_win
        pf_fifo #(.W(MRECW), .DEPTH(LBD + 8), .RL(LB_RL), .STYLE(LB_STYLE)) u_lb1 (
            .clk, .rst(rst || pass_start), .push(acc), .din(ps[k]), .pop(acc && lprimed),
            .dout(lb1_q[k]), .head_valid(lb1_hv[k]), .head_valid2(lb1_hv2[k]), .count(), .full());
        pf_fifo #(.W(MRECW), .DEPTH(LBD + 8), .RL(LB_RL), .STYLE(LB_STYLE)) u_lb2 (
            .clk, .rst(rst || pass_start), .push(acc), .din(lb1_q[k]), .pop(acc && lprimed),
            .dout(lb2_q[k]), .head_valid(lb2_hv[k]), .head_valid2(lb2_hv2[k]), .count(), .full());
        always_ff @(posedge clk) begin
            if (acc) begin
                for (int i = 0; i < 3; i++) begin
                    win[k][i][0] <= win[k][i][1];
                    win[k][i][1] <= win[k][i][2];
                end
                win[k][2][2] <= ps[k];
                win[k][1][2] <= lb1_q[k];
                win[k][0][2] <= lb2_q[k];
            end
        end
    end

    always_ff @(posedge clk) begin
        if (rst || pass_start) begin
            wp <= '0; wr <= '0; wc <= '0; cvalid <= 1'b0;
            lprimed <= 1'b0; pprimed <= 1'b0;
        end else begin
            cvalid <= issue;
            if (acc) begin
                if (wc != nxp - 1) wc <= wc + 1;
                else begin
                    wc <= '0;
                    lprimed <= 1'b1;
                    if (wr != nyp - 1) wr <= wr + 1;
                    else begin wr <= '0; wp <= wp + 1; pprimed <= 1'b1; end
                end
            end
        end
    end

    // datapath inputs: the neighbour of direction q is the cell at x - c_q
    localparam int CP = NP == 3 ? 1 : 0;   // plane of the centre in the window

    logic dp_ovalid;
    rec_t dp_orec;
    if (MX != 0) begin : g_mx
        // unpacked window: 18-bit integers, solid flag in bit 162
        logic [8:0][17:0] kc, kn;
        logic [8:0] ks;
        logic [8:0][1:0] kw;
        always_comb begin
            for (int q = 0; q < 9; q++) begin
                kc[q] = win[0][1][1][q*18 +: 18];
                kn[q] = win[0][1 - CY[q]][1 - CX[q]][q*18 +: 18];
                ks[q] = win[0][1 - CY[q]][1 - CX[q]][162];
                kw[q] = win[0][1 - CY[q]][1 - CX[q]][1:0];
            end
        end
        // lattice index of the centre cell (cells leave in order), hash of the step
        logic [31:0] cidx, st;
        always_ff @(posedge clk) begin
            if (pass_start) cidx <= mx_cbase;
            else if (cvalid) cidx <= cidx + 1;
        end
        lowbias32 u_st (.clk, .x(mx_step ^ 32'h9e3779b9), .y(st));
        // tile of the centre cell (REF = 1): x and the slab row, as cidx
        logic [15:0] ex, ey;
        always_ff @(posedge clk) begin
            if (pass_start) begin ex <= '0; ey <= '0; end
            else if (cvalid) begin
                if (ex == nx - 1) begin ex <= '0; ey <= ey + 1; end
                else ex <= ex + 1;
            end
        end
        logic [RTW-1:0] sig_ra;
        logic [8:0][19:0] enc_sig;
        logic [8:0][17:0] dp_n;
        logic [2:0][27:0] dp_t;
        lbm_mx_dp #(.REF(REF), .TW(RTW), .SIG_RL(3)) u_dp (
            .clk, .rst, .in_valid(cvalid), .in_solid(win[0][1][1][162]), .in_wid(win[0][1][1][1:0]),
            .ctr(kc), .nb(kn), .nbs(ks), .nwid(kw), .cidx, .st, .E(mx_E), .mwk1(mx_mwk1),
            .Fx18(mx_Fx18), .Fy18(mx_Fy18),
            .om, .cs, .halfF(halfF[1:0]), .Fc(Fc[1:0]), .cF,
            .out_valid(dp_ovalid), .out_rec(dp_orec), .enc_err(mx_err),
            .in_tile({RTYW'(ey >> $clog2(RB_TILE)), RTXW'(ex >> $clog2(RB_TILE))}),
            .sig_ra, .sig_rd(enc_sig), .out_n(dp_n), .out_t(dp_t));
        if (REF != 0) begin : g_ref
            logic lr_err;
            lbm_ref #(.MAX_NX(MAX_NX), .MAX_NY(MAX_NY), .B(RB_TILE)) u_ref (
                .clk, .rst, .pass_start,
                .mode(ref_mode), .refresh(ref_refresh), .rquo(ref_rquo), .nx, .nloc,
                .trow0(ref_trow0), .E(mx_E), .bdec(ref_bdec), .benc(ref_benc), .bnew(ref_bnew),
                .dec_re, .dec_sel, .dec_a, .dec_sig,
                .enc_a(sig_ra), .enc_sig,
                .sum_v(dp_ovalid), .sum_fl(!dp_orec[255]), .sum_n(dp_n), .sum_t(dp_t),
                .busy(ref_busy), .err(lr_err),
                .lk_first(ref_lk_first), .lk_last(ref_lk_last), .lk_tx(ref_lk_tx),
                .lk_bank(ref_lk_bank), .lk_d(ref_lk_d),
                .lo_we(ref_lo_we), .lo_tx(ref_lo_tx), .lo_bank(ref_lo_bank), .lo_d(ref_lo_d),
                .hi_we(ref_hi_we), .hi_tx(ref_hi_tx), .hi_bank(ref_hi_bank), .hi_d(ref_hi_d),
                .h_own(ref_h_own), .h_lo(ref_h_lo), .h_hi(ref_h_hi), .h_tab(ref_h_tab),
                .h_a(ref_h_a), .h_wd(ref_h_wd), .h_rd(ref_h_rd));
            assign ref_err = lr_err | ref_kerr;
            // synthesis translate_off
            initial if (PACK == 0) $fatal(1, "lbm_cu: REF = 1 needs PACK = 1");
            // synthesis translate_on
        end else begin : g_noref
            assign enc_sig = '0;
        end
    end else begin : g_fp
        logic [Q-1:0][SW-1:0] ctr, nb;
        logic [Q-1:0] nbs;
        always_comb begin
            for (int q = 0; q < Q; q++) begin
                ctr[q] = win[CP][1][1][q*SW +: SW];
                nb[q]  = win[CP - CZ[q]][1 - CY[q]][1 - CX[q]][q*SW +: SW];
                nbs[q] = win[CP - CZ[q]][1 - CY[q]][1 - CX[q]][Q*SW];
            end
        end
        lbm_dp #(.RECW(RECW), .SW(SW)) u_dp (
            .clk, .in_valid(cvalid), .in_solid(win[CP][1][1][Q*SW]), .in_rec(win[CP][1][1]),
            .ctr, .nb, .nbs, .om, .cs, .halfF(halfF[D-1:0]), .Fc(Fc[D-1:0]), .cF,
            .out_valid(dp_ovalid), .out_rec(dp_orec));
        assign mx_err = 1'b0;
    end

    // ------------------------------------------------------------ output lanes and writes
    // one FIFO per lane; a record's place is free when every lane has
    // written its beat (ahead[j]: beats lane j wrote beyond the slowest one)
    localparam int OCW = $clog2(OUT_RECS + 1);
    logic [NL-1:0] out_pop, out_hv, ahead_nz;
    logic [NL-1:0][DW-1:0] out_dout;
    logic [NL-1:0][OCW-1:0] ahead;
    logic common;
    logic          wa_act;
    logic [AW-1:0] waddr;
    logic [BCW-1:0] wburst;            // next burst, valid when wb_ok
    logic          wb_ok, aw_push;
    logic [NL-1:0] awf_full, awf_empty, lane_idle;
    if (PACK == 0) begin : g_out3
        for (genvar j = 0; j < NL; j++) begin : g_out
            pf_fifo #(.W(DW), .DEPTH(OUT_RECS), .RL(2), .STYLE("block")) u_out (
                .clk, .rst, .push(dp_ovalid), .din(dp_orec[j*DW +: DW]), .pop(out_pop[j]),
                .dout(out_dout[j]), .head_valid(out_hv[j]), .head_valid2(), .count(), .full());
            assign ahead_nz[j] = ahead[j] != 0;
        end
        assign common = &(ahead_nz | out_pop);
        always_ff @(posedge clk) begin
            if (rst) begin
                credit <= OCW'(OUT_RECS);
                ahead <= '0;
            end else begin
                credit <= credit - OCW'(issue) + OCW'(common);
                for (int j = 0; j < NL; j++) ahead[j] <= ahead[j] + OCW'(out_pop[j]) - OCW'(common);
            end
        end

        assign cr1 = credit != 0;
        assign cr2 = credit >= 2;
        assign tw_v = 1'b0;
    end else begin : g_outp
        // packer. P0: size of the result (6 bits for a solid cell, 4 + 9 w
        // for a fluid one), bit offset in the current beat, end of row.
        // P1: the cell ORed into the partial beat at that offset; a full
        // beat is emitted, and at the end of a row the partial one too
        // (zeros after the stream). At most two beats a cycle, into a small
        // queue that feeds the output FIFO one a cycle.
        // MX = 0 (dense FP32): every cell is PW bits, up to two full beats
        // and the flush of the row's last one.
        localparam int CRW = $clog2(OUT_RECS + 1) + 2;
        localparam int CMBW = 256 + PW;        // partial beat plus one cell
        localparam int OQ = MX != 0 ? 4 : 12;  // beats queued for the output FIFO
        localparam int OQW = $clog2(OQ + 4);
        logic [15:0] px, plen_w;
        logic [7:0]  pn;
        logic        p1v, p1flush, p1end;
        logic [1:0]  p1nf;                     // full beats
        logic [PW-1:0] p1c;
        logic [7:0]  p1n;
        always_ff @(posedge clk) begin
            logic sol;
            logic [PW-1:0] cb;
            logic [9:0] sz, e;
            if (MX != 0) begin
                sol = dp_orec[255];
                sz  = sol ? 10'd6 : 10'd4 + 10'd9 * (10'(dp_orec[3:0]) + 10'd4);
                cb  = sol ? PW'({dp_orec[1:0], 4'hF}) : dp_orec[PW-1:0] & ((PW'(1) << sz) - PW'(1));
            end else begin
                sz  = 10'(PW);
                cb  = dp_orec[PW-1:0];
            end
            e   = 10'(pn) + sz;
            p1v <= dp_ovalid && !(rst || pass_start);
            p1c <= cb; p1n <= pn; p1nf <= 2'(e >> 8);
            p1end <= px == nx - 1; p1flush <= px == nx - 1 && e[7:0] != 8'd0;
            if (rst || pass_start) begin
                px <= '0; pn <= '0;
            end else if (dp_ovalid) begin
                px <= px == nx - 1 ? 16'd0 : px + 1;
                pn <= px == nx - 1 ? 8'd0 : e[7:0];
            end
        end
        logic [255:0] part;
        logic [CMBW-1:0] cmb;
        logic [767:0] cmb3;
        logic [1:0]   ne;
        assign cmb  = CMBW'(part) | (CMBW'(p1c) << p1n);
        assign cmb3 = 768'(cmb);
        assign ne   = p1nf + 2'(p1flush);
        // row lengths, to the write side
        logic rlf_e, rlf_pop;
        logic [15:0] rlf_d;
        logic [31:0] wgen;             // beats generated in this pass
        sync_fifo #(.W(16), .DEPTH(OUT_RECS + 8)) u_rlf (
            .clk, .rst(rst || pass_start), .push(p1v && p1end), .din(plen_w + 16'(ne)),
            .pop(rlf_pop), .dout(rlf_d), .empty(rlf_e), .full(), .count());
        logic [OQ-1:0][255:0] oq;
        logic [OQW-1:0] oqn;
        logic o_push;
        logic [255:0] o_din;
        always_ff @(posedge clk) begin
            logic [OQ+2:0][255:0] tq5;
            logic [OQW-1:0] n;
            if (rst || pass_start) begin
                part <= '0; plen_w <= '0; wgen <= '0; oqn <= '0; o_push <= 1'b0;
            end else begin
                if (p1v) begin
                    part   <= p1end ? 256'd0 : cmb3[256 * p1nf +: 256];
                    plen_w <= p1end ? 16'd0 : plen_w + 16'(ne);
                    wgen   <= wgen + 32'(ne);
                end
                tq5 = '0;
                for (int i = 0; i < OQ; i++) tq5[i] = oq[i];
                n = oqn;
                for (int b = 0; b < 3; b++)
                    if (p1v && 2'(b) < ne) begin tq5[n] = cmb3[256 * b +: 256]; n = n + 1; end
                o_push <= n != '0;
                o_din  <= tq5[0];
                for (int i = 0; i < OQ; i++) oq[i] <= tq5[i + 1];
                oqn <= n != '0 ? n - 1 : '0;
                // synthesis translate_off
                if (n > OQW'(OQ + 1)) $error("lbm_cu: packer queue overflow (%0d beats)", n);
                // synthesis translate_on
            end
        end
        pf_fifo #(.W(DW), .DEPTH(OUT_RECS), .RL(2), .STYLE("block")) u_out (
            .clk, .rst, .push(o_push), .din(o_din), .pop(out_pop[0]),
            .dout(out_dout[0]), .head_valid(out_hv[0]), .head_valid2(), .count(), .full());
        // places for results in the output FIFO: an issued cell takes RES,
        // gives back RES - (beats it produced) when packed, and every beat
        // written gives one back. mx (RES = 1): a cell is under a beat; the
        // partial beat can add one beat beyond the cells counted, and the
        // queue holds some: the FIFO has slack. Dense FP32 (RES = 3): a cell
        // can produce up to three beats (two full ones and the row's flush),
        // so each takes its worst case; with one place per cell, cells in
        // the datapath while the write channel stalled overfilled the FIFO
        // (DDR4).
        localparam int RES = MX != 0 ? 1 : 3;
        logic signed [CRW-1:0] pcr;
        always_ff @(posedge clk) begin
            if (rst) pcr <= CRW'(OUT_RECS - 8);
            else pcr <= pcr - (issue ? CRW'(RES) : CRW'(0)) + (p1v ? CRW'(RES) - CRW'(ne) : CRW'(0))
                        + CRW'(out_pop[0]);
        end
        if (MX != 0) begin : g_nopace
            assign cr1 = pcr >= 1;
            assign cr2 = pcr >= 2;
        end else begin : g_pace
            // token bucket: 256 bits a cycle; a cell costs PW, the row's
            // last cell also the padding of its last beat. Issue needs room
            // for the largest cost (once, or twice when issuing now).
            localparam int TC = PW + 256, TMAX = 5 * 256;
            logic [11:0] tk, pad;
            always_ff @(posedge clk) pad <= 12'((((32'(nx) * 32'(PW) + 32'd255) >> 8) << 8) - 32'(nx) * 32'(PW));
            always_ff @(posedge clk) begin
                logic [12:0] t;
                if (rst) tk <= 12'(TMAX);
                else begin
                    t = 13'(tk) + 13'd256 - (issue ? 13'(PW) + (wc == nxp - 1 ? 13'(pad) : 13'd0) : 13'd0);
                    tk <= t > 13'(TMAX) ? 12'(TMAX) : 12'(t);
                end
            end
            assign cr1 = pcr >= RES && tk >= 12'(TC);
            assign cr2 = pcr >= 2 * RES && tk >= 12'(2 * TC);
        end

        // write side: the bursts of each row from the start of its region;
        // a row is written as its beats come, in full bursts, and its last
        // burst once its length is known. Then its length goes in the table.
        logic [15:0] wrow;
        logic [AW-1:0] wrbase;
        logic [31:0] wrq_row, wreq, avail;
        logic known;
        assign known   = !rlf_e;
        assign avail   = known ? 32'(rlf_d) - wrq_row : wgen - wreq;
        assign rlf_pop = wa_act && !wb_ok && known && avail == 0;
        assign tw_v    = rlf_pop;
        assign tw_row  = wrow;
        assign tw_len  = rlf_d;
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                wa_act <= pass_start; waddr <= dst; wrbase <= dst; wrow <= '0;
                wrq_row <= '0; wreq <= '0; wb_ok <= 1'b0; pass_done <= 1'b0;
            end else begin
                pass_done <= 1'b0;
                if (!wb_ok) begin
                    if (rlf_pop) begin
                        wrow <= wrow + 1;
                        wrbase <= wrbase + AW'(rowb);
                        waddr <= wrbase + AW'(rowb);
                        wrq_row <= '0;
                        if (wrow == nloc - 1) wa_act <= 1'b0;
                    end else if (wa_act && (known ? avail != 0 : avail >= 32'(burst_beats(waddr, 32'(MAXBEATS))))) begin
                        wburst <= burst_beats(waddr, avail);
                        wb_ok  <= 1'b1;
                    end
                end else if (aw_push) begin
                    waddr   <= waddr + AW'(32'(wburst) * BB);
                    wrq_row <= wrq_row + 32'(wburst);
                    wreq    <= wreq + 32'(wburst);
                    wb_ok   <= 1'b0;
                end
                if (!wa_act && &lane_idle && busy && !pass_done && !pass_start && !(REF != 0 && ref_busy))
                    pass_done <= 1'b1;
            end
        end
    end

    // write addresses: the destination is written in order, one byte range
    // per lane; the bursts go to every lane's address FIFO
    logic [31:0]   wleft;              // beats per lane not yet requested
    assign aw_push = wa_act && wb_ok && !(|awf_full);

    for (genvar j = 0; j < NL; j++) begin : g_w
        logic [AW-1:0] a; logic [7:0] l;
        logic [3:0] aw_out;            // bursts requested, data not finished
        logic [31:0] b_left;           // bursts without a response
        logic bl_push, bl_pop, bl_empty;
        logic [7:0] bl_dout;
        logic [BCW-1:0] wbeat;
        sync_fifo #(.W(AW + 8), .DEPTH(AFD)) u_awf (
            .clk, .rst(rst || pass_start), .push(aw_push),
            .din({waddr + AW'(64'(j) * LANE_STRIDE), 8'(wburst - 1)}),
            .pop(m_awvalid[j] && m_awready[j]), .dout({a, l}),
            .empty(awf_empty[j]), .full(awf_full[j]), .count());
        assign m_awaddr[j]  = a;
        assign m_awlen[j]   = l;
        assign m_awvalid[j] = !awf_empty[j] && 32'(aw_out) < MAX_OUT_AW;
        // burst lengths for the W channel, in AW order
        assign bl_push = m_awvalid[j] && m_awready[j];
        sync_fifo #(.W(8), .DEPTH(MAX_OUT_AW)) u_bl (
            .clk, .rst(rst || pass_start), .push(bl_push), .din(l), .pop(bl_pop), .dout(bl_dout),
            .empty(bl_empty), .full(), .count());
        assign m_wvalid[j] = out_hv[j] && !bl_empty;
        assign m_wdata[j]  = out_dout[j];
        assign m_wlast[j]  = wbeat == BCW'(bl_dout);
        assign out_pop[j]  = m_wvalid[j] && m_wready[j];
        assign bl_pop      = out_pop[j] && m_wlast[j];
        assign m_bready[j] = 1'b1;
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                aw_out <= '0; wbeat <= '0; b_left <= '0;
            end else begin
                aw_out <= aw_out + 4'(bl_push) - 4'(bl_pop);
                b_left <= b_left + 32'(bl_push) - 32'(m_bvalid[j]);
                if (out_pop[j]) wbeat <= m_wlast[j] ? '0 : wbeat + 1'b1;
            end
        end
        assign lane_idle[j] = awf_empty[j] && aw_out == 0 && b_left == 0 && !m_bvalid[j];
    end

    if (PACK == 0) begin : g_wa3
        always_ff @(posedge clk) begin
            if (rst || pass_start) begin
                wa_act <= pass_start; waddr <= dst; wleft <= ncells; wb_ok <= 1'b0;
                pass_done <= 1'b0;
            end else begin
                pass_done <= 1'b0;
                if (!wb_ok) begin
                    wburst <= burst_beats(waddr, wleft);
                    wb_ok  <= 1'b1;
                end else if (aw_push) begin
                    waddr <= waddr + AW'(32'(wburst) * BB);
                    wleft <= wleft - 32'(wburst);
                    wb_ok <= 1'b0;
                    if (wleft == 32'(wburst)) wa_act <= 1'b0;
                end
                if (!wa_act && wleft == 0 && &lane_idle && busy && !pass_done && !pass_start)
                    pass_done <= 1'b1;
            end
        end
    end

    // ------------------------------------------------------------ row length table (PACK)
    if (PACK != 0) begin : g_tab
        localparam int TR = $clog2(MAX_NY);
        logic [15:0] ltab [2 * MAX_NY];
        logic        t_we, t_wb;
        logic [15:0] t_wr, t_wd;
        logic [TR:0] t_ra;
        assign t_ra = busy ? {pk_sbuf, TR'(po - 1)} : {pk_hbuf, TR'(pk_hrow)};
        // writes are registered first (timing); a row's length lands one
        // cycle after its last burst, long before the step barrier lets any
        // unit read it
        always_ff @(posedge clk) begin
            t_we <= !rst && (tw_v || pk_hwe);
            t_wb <= tw_v ? !pk_sbuf : pk_hbuf;
            t_wr <= tw_v ? tw_row : pk_hrow;
            t_wd <= tw_v ? tw_len : pk_hdata;
        end
        always_ff @(posedge clk) begin
            if (t_we) begin
                ltab[{t_wb, TR'(t_wr)}] <= t_wd;
                if (t_wr == 16'(0)) pk_first[t_wb] <= t_wd;
                if (t_wr == nloc - 1) pk_last[t_wb] <= t_wd;
            end
            tq <= ltab[t_ra];
            pk_hq <= tq;
        end
    end else begin : g_notab
        assign pk_hq = '0;
        assign pk_first = '0;
        assign pk_last = '0;
    end

    if (REF == 0) begin : g_noref_out
        assign ref_busy = 1'b0;
        assign ref_err = 1'b0;
        assign ref_lk_first = 1'b0; assign ref_lk_last = 1'b0;
        assign ref_lk_tx = '0; assign ref_lk_bank = '0; assign ref_lk_d = '0;
        assign ref_h_rd = '0;
        assign dec_sig = '0;
    end
endmodule
