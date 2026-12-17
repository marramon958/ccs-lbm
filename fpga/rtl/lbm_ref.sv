// Tile reference of one unit: the tables of
// sigma, the tile sums of the stored state and the sigma unit.
// Bit-exact with mx_ref_update and sim_step_mx of model/lbmref.c.
//
// Tiles. B x B cells (B a power of two). Tile (tx, ty) of the unit's slab
// covers cells x in [B tx, B tx + B), local rows [B ty, B ty + B); the slab
// starts on a multiple of B rows (lbm_top), so its tiles are the lattice's
// tiles trow0 + ty. Tables are addressed {ty, tx} (TYW + TXW bits).
//
// Tables. Three banks of NTY x NTX entries of nine 20-bit sigma_q (q in
// [20q +: 20]) for the unit's own tiles, and three banks of NTX entries for
// each halo row of tiles (lo: the last row of tiles of the unit before,
// hi: the first of the unit after; with one unit both are its own). The
// roles rotate at the step barrier (lbm_top): bdec, read by the decode;
// benc, read by the encoder; bnew, written by the sigma unit on a refresh
// step. bnew is never bdec or benc. Each bank has a port A (the write, or
// the decode read, or the host read when the unit is idle) and a port B
// (the encoder read). Reads take RL = 3 cycles (RAM, its output register,
// and the role multiplexer). mode 0: the decode and the encoder see 0.
//
// Tile sums. sum_v comes with every cell that leaves the datapath, in order
// (x fastest, local rows 0..nloc-1): sum_fl (fluid), the residuals n_q and
// T(sig) of the sigma it was encoded with. The moments of the full k are
// S0 = sum a_q n_q + T0, S1 = sum a_q c_qx n_q + T1, S2 likewise (a = 16,
// 4, 1). Two stages add a cell's moments; a run of B cells of a row is
// summed in a register and then added into the accumulator of its tile
// column (a read-modify-write: two cycles; consecutive runs of one column
// are nx cycles apart). The accumulator has two halves, by the parity of
// the row of tiles. The last row of a row of tiles (local row B - 1 mod B,
// or the slab's last row) completes it, and its tiles go to the sigma unit.
//
// Sigma unit (only on refresh steps, refresh = t mod K == 0 for the store t
// of this pass). mode 1, one tile a cycle, fully pipelined:
//   D = S0 / 36 nf, J = S / 36 nf (C division), by m = |S| >> 2,
//   e = (m C[nf]) >> 24, C[nf] = floor(2^24 / 9 nf), e + 1 if m - 9 nf e >=
//   9 nf, sign restored (model/divcheck.c: exact for |S| <= 75 497 472);
//   sig_q = D + 3 c.J + ((9 (c.J)^2 - 3 J.J) >> (E + 1)), 0 if nf = 0.
// mode 2: sig_q = (lowbias32(st ^ j) & 2047) - 1024, j = 9 (lattice tile
// index) + q, st = lowbias32((t / K) 0x2545f491 ^ 0x5bd1e995), one q a
// cycle. The row of tiles must be done before the row of tiles after the
// next one completes (B nx cycles at the least): 9 ntx < B nx for B >= 4.
// The results go into bank bnew and, for the first / last row of tiles of
// the slab, out on the halo link (lk_first, lk_last) to the neighbours.
// busy: a cell or a tile is still on its way (the unit's pass waits).
// err (sticky until reset): a sum outside the range of the division, |J|
// >= 2^16 (the squares are 18 x 18 bits), a sigma outside 20 bits.
module lbm_ref #(
    parameter int MAX_NX = 1024,
    parameter int MAX_NY = 1024,       // rows of a slab, at most
    parameter int B      = 4,
    localparam int LB    = $clog2(B),
    localparam int NTX   = MAX_NX / B,
    localparam int NTY   = (MAX_NY + B - 1) / B,
    localparam int TXW   = NTX > 1 ? $clog2(NTX) : 1,
    localparam int TYW   = NTY > 1 ? $clog2(NTY) : 1,
    localparam int TW    = TXW + TYW
) (
    input  logic                 clk,
    input  logic                 rst,
    input  logic                 pass_start,
    // run constants (stable during a pass)
    input  logic [1:0]           mode,        // 0 off, 1 equilibrium of the tile, 2 random
    input  logic                 refresh,     // this pass is a refresh step
    input  logic [31:0]          rquo,        // t / K of this pass (mode 2)
    input  logic [15:0]          nx, nloc,
    input  logic [15:0]          trow0,       // lattice row of tiles of the slab's first
    input  logic [5:0]           E,
    input  logic [1:0]           bdec, benc, bnew,
    // decode read (address with dec_re, data RL cycles later); dec_sel 0 own, 1 lo, 2 hi
    input  logic                 dec_re,
    input  logic [1:0]           dec_sel,
    input  logic [TW-1:0]        dec_a,
    output logic [8:0][19:0]     dec_sig,
    // encoder read
    input  logic [TW-1:0]        enc_a,
    output logic [8:0][19:0]     enc_sig,
    // cells leaving the datapath
    input  logic                 sum_v,
    input  logic                 sum_fl,
    input  logic [8:0][17:0]     sum_n,
    input  logic [2:0][27:0]     sum_t,
    output logic                 busy,
    output logic                 err,
    // halo link out: sigma_new of a tile of the first / last row of tiles
    output logic                 lk_first, lk_last,
    output logic [TXW-1:0]       lk_tx,
    output logic [1:0]           lk_bank,
    output logic [8:0][19:0]     lk_d,
    // halo link in: from the unit before (lo) and after (hi)
    input  logic                 lo_we,
    input  logic [TXW-1:0]       lo_tx,
    input  logic [1:0]           lo_bank,
    input  logic [8:0][19:0]     lo_d,
    input  logic                 hi_we,
    input  logic [TXW-1:0]       hi_tx,
    input  logic [1:0]           hi_bank,
    input  logic [8:0][19:0]     hi_d,
    // host (unit idle): writes of the own / lo / hi entry, table 0 = sigma_dec, 1 = sigma_enc
    input  logic                 h_own, h_lo, h_hi,
    input  logic                 h_tab,
    input  logic [TW-1:0]        h_a,
    input  logic [8:0][19:0]     h_wd,
    output logic [8:0][19:0]     h_rd         // own entry h_a of table h_tab
);
    typedef logic [179:0] sig_t;
    localparam int NT = NTX * NTY;

    // ------------------------------------------------------------ tables
    logic        wr_v;                 // sigma unit write
    logic [TW-1:0] wr_a;
    sig_t        wr_d;
    logic [1:0]  hbank;
    assign hbank = h_tab ? benc : bdec;
    sig_t own_a [3], own_b [3], lo_q [3], hi_q [3];
    for (genvar b = 0; b < 3; b++) begin : g_bank
        (* ram_style = "ultra" *) sig_t m [NT];
        logic we;
        logic [TW-1:0] aa;
        sig_t wd, a1, a2, b1, b2;
        assign we = (wr_v && bnew == 2'(b)) || (h_own && hbank == 2'(b));
        assign aa = we ? (wr_v ? wr_a : h_a) : (dec_re ? dec_a : h_a);
        assign wd = wr_v ? wr_d : h_wd;
        // port A in no-change mode (no read while it writes), the only write
        // mode URAM has; the read is never wanted then, since aa is the write
        // address (the bank written is not the one decoding, and the host
        // reads only in cycles it does not write)
        always_ff @(posedge clk) begin
            if (we) m[aa] <= wd;
            else    a1 <= m[aa];
            a2 <= a1;
            b1 <= m[enc_a]; b2 <= b1;
        end
        assign own_a[b] = a2;
        assign own_b[b] = b2;
        // halo rows: written by the link (or the host), read by the decode
        (* ram_style = "block" *) sig_t ml [NTX];
        (* ram_style = "block" *) sig_t mh [NTX];
        logic wl, wh;
        logic [TXW-1:0] al, ah;
        sig_t l1, l2, h1, h2;
        assign wl = (lo_we && lo_bank == 2'(b)) || (h_lo && hbank == 2'(b));
        assign wh = (hi_we && hi_bank == 2'(b)) || (h_hi && hbank == 2'(b));
        assign al = wl ? (lo_we ? lo_tx : h_a[TXW-1:0]) : dec_a[TXW-1:0];
        assign ah = wh ? (hi_we ? hi_tx : h_a[TXW-1:0]) : dec_a[TXW-1:0];
        always_ff @(posedge clk) begin
            if (wl) ml[al] <= lo_we ? lo_d : h_wd;
            if (wh) mh[ah] <= hi_we ? hi_d : h_wd;
            l1 <= ml[al]; l2 <= l1;
            h1 <= mh[ah]; h2 <= h1;
        end
        assign lo_q[b] = l2;
        assign hi_q[b] = h2;
    end
    // third cycle: the role multiplexers
    logic [1:0] dsel1, dsel2;
    always_ff @(posedge clk) begin
        dsel1 <= dec_sel; dsel2 <= dsel1;
        dec_sig <= mode == 2'd0 ? '0 :
                   dsel2 == 2'd1 ? lo_q[bdec] : dsel2 == 2'd2 ? hi_q[bdec] : own_a[bdec];
        enc_sig <= mode == 2'd0 ? '0 : own_b[benc];
        h_rd    <= own_a[hbank];
    end

    // ------------------------------------------------------------ tile sums
    // T0: moments of a cell (four stages, two operands per add); position of the cell
    logic [15:0] ox, oy;               // the cell of sum_v
    logic signed [31:0] n0a, p12, p34, p56, p78, d13, d24, d56, d78;
    logic signed [31:0] n0b, q0b, xb, z1b, z2b, d13b, d24b;
    logic signed [31:0] ac, xc, t1c, t2c;
    logic signed [31:0] cm0, cm1, cm2;
    logic [2:0][31:0] ta, tb, tc;
    logic [3:0]  cv, cf;
    logic [3:0][15:0] cx, cy;
    logic        c2v, c2f;
    logic [15:0] c2x, c2y;
    always_ff @(posedge clk) begin
        logic signed [31:0] n [9];
        for (int q = 0; q < 9; q++) n[q] = 32'($signed(sum_n[q]));
        n0a <= n[0]; p12 <= n[1] + n[2]; p34 <= n[3] + n[4]; p56 <= n[5] + n[6]; p78 <= n[7] + n[8];
        d13 <= n[1] - n[3]; d24 <= n[2] - n[4]; d56 <= n[5] - n[6]; d78 <= n[7] - n[8];
        for (int i = 0; i < 3; i++) ta[i] <= 32'($signed(sum_t[i]));
        n0b <= n0a; q0b <= p12 + p34; xb <= p56 + p78; z1b <= d56 - d78; z2b <= p56 - p78;
        d13b <= d13; d24b <= d24; tb <= ta;
        ac <= (n0b <<< 4) + (q0b <<< 2); xc <= xb + $signed(tb[0]);
        t1c <= (d13b <<< 2) + z1b; t2c <= (d24b <<< 2) + z2b; tc <= tb;
        cm0 <= ac + xc; cm1 <= t1c + $signed(tc[1]); cm2 <= t2c + $signed(tc[2]);
        cf <= {cf[2:0], sum_fl}; cx <= {cx[2:0], ox}; cy <= {cy[2:0], oy};
        if (rst || pass_start) begin
            ox <= '0; oy <= '0; cv <= '0;
        end else begin
            cv <= {cv[2:0], sum_v};
            if (sum_v) begin
                if (ox == nx - 1) begin ox <= '0; oy <= oy + 1; end
                else ox <= ox + 1;
            end
        end
    end
    assign c2v = cv[3];
    assign c2f = cf[3];
    assign c2x = cx[3];
    assign c2y = cy[3];

    // T1: run of B cells of a row (register), flushed at its last cell
    typedef struct packed {
        logic signed [31:0] s0, s1, s2;
        logic [2*LB:0]      nf;       // up to B^2
    } acc_t;
    acc_t run_s, f_s, f2_s;
    logic f_v, f_init, f_done, f_end, f_par;
    logic [TXW-1:0] f_tx;
    logic [TYW-1:0] f_ty;
    always_ff @(posedge clk) begin
        acc_t ns;
        logic first, last;
        first = c2x[LB-1:0] == '0;
        last  = c2x[LB-1:0] == LB'(B - 1) || c2x == nx - 1;
        ns.s0 = (first ? 32'sd0 : run_s.s0) + (c2f ? cm0 : 32'sd0);
        ns.s1 = (first ? 32'sd0 : run_s.s1) + (c2f ? cm1 : 32'sd0);
        ns.s2 = (first ? 32'sd0 : run_s.s2) + (c2f ? cm2 : 32'sd0);
        ns.nf = (first ? '0 : run_s.nf) + (2*LB+1)'(c2f);
        if (c2v) run_s <= ns;
        f_v    <= c2v && last && !(rst || pass_start);
        f_s    <= ns;
        f_tx   <= TXW'(c2x >> LB);
        f_ty   <= TYW'(c2y >> LB);
        f_par  <= c2y[LB];
        f_init <= c2y[LB-1:0] == '0;
        f_done <= c2y[LB-1:0] == LB'(B - 1) || c2y == nloc - 1;
        f_end  <= c2x == nx - 1;
    end

    // T2-T3: read-modify-write of the column's accumulator
    (* ram_style = "distributed" *) acc_t acc0 [NTX];
    (* ram_style = "distributed" *) acc_t acc1 [NTX];
    acc_t ar0, ar1;                    // registered reads
    logic f2_v, f2_init, f2_done, f2_end, f2_par;
    logic [TXW-1:0] f2_tx;
    logic [TYW-1:0] f2_ty;
    logic [TXW-1:0] su_tx;             // sigma unit read
    logic su_par;
    always_ff @(posedge clk) begin
        acc_t sum, rd;
        // the half being summed is read by the RMW, the other one by the sigma unit
        ar0 <= acc0[(f_v && !f_par) ? f_tx : su_tx];
        ar1 <= acc1[(f_v &&  f_par) ? f_tx : su_tx];
        f2_v <= f_v && !(rst || pass_start); f2_s <= f_s; f2_tx <= f_tx; f2_ty <= f_ty;
        f2_par <= f_par; f2_init <= f_init; f2_done <= f_done; f2_end <= f_end;
        rd = f2_par ? ar1 : ar0;
        sum.s0 = (f2_init ? 32'sd0 : rd.s0) + f2_s.s0;
        sum.s1 = (f2_init ? 32'sd0 : rd.s1) + f2_s.s1;
        sum.s2 = (f2_init ? 32'sd0 : rd.s2) + f2_s.s2;
        sum.nf = (f2_init ? '0 : rd.nf) + f2_s.nf;
        if (f2_v && !f2_par) acc0[f2_tx] <= sum;
        if (f2_v &&  f2_par) acc1[f2_tx] <= sum;
        // synthesis translate_off
        if (f_v && f2_v && f_tx == f2_tx && f_par == f2_par)
            $error("lbm_ref: back-to-back flush of one column (nx too small)");
        // synthesis translate_on
    end

    // rows of tiles complete, for the sigma unit
    logic rq_e, rq_pop, rq_push;
    logic [TYW:0] rq_d;
    assign rq_push = f2_v && f2_done && f2_end;
    sync_fifo #(.W(TYW + 1), .DEPTH(4)) u_rq (
        .clk, .rst(rst || pass_start), .push(rq_push), .din({f2_par, f2_ty}), .pop(rq_pop),
        .dout(rq_d), .empty(rq_e), .full(), .count());

    // ------------------------------------------------------------ sigma unit: issue
    logic [15:0] ntx, ntr;
    always_ff @(posedge clk) begin
        ntx <= (nx + 16'(B - 1)) >> LB;
        ntr <= (nloc + 16'(B - 1)) >> LB;
    end
    logic        it_act, it_v;          // iterating over the row of tiles; it_v: an issue now
    logic [TYW-1:0] it_ty;
    logic [TXW-1:0] it_tx;
    logic [3:0]  it_q;                  // mode 2: direction
    logic [31:0] it_j;                  // mode 2: 9 tile + q
    logic [1:0]  it_setup;
    logic [31:0] tbase;
    assign rq_pop = !rq_e && !it_act;
    assign su_tx = it_tx;
    assign it_v = it_act && it_setup == 2'd0;
    always_ff @(posedge clk) begin
        if (rst || pass_start) begin
            it_act <= 1'b0; it_setup <= '0;
        end else if (rq_pop) begin
            // a row of tiles: only on a refresh step
            it_act <= refresh && mode != 2'd0;
            it_ty <= rq_d[TYW-1:0]; su_par <= rq_d[TYW];
            it_tx <= '0; it_q <= '0; it_setup <= 2'd2;
        end else if (it_act && it_setup != 2'd0) begin
            // mode 2: lattice index of the row's first tile, times 9
            if (it_setup == 2'd2) tbase <= (32'(trow0) + 32'(it_ty)) * 32'(ntx);
            else it_j <= tbase * 32'd9;
            it_setup <= it_setup - 1'b1;
        end else if (it_act) begin
            it_j <= it_j + 1;
            if (mode == 2'd1 || it_q == 4'd8) begin
                it_q <= '0;
                if (32'(it_tx) == 32'(ntx) - 1) it_act <= 1'b0;
                it_tx <= it_tx + 1'b1;
            end else
                it_q <= it_q + 1'b1;
        end
    end
    // an issue (it_v) reads the accumulator at it_tx (stage 1 holds the data)

    // ------------------------------------------------------------ mode 1: the equilibrium
    localparam int NP = 17;            // pipeline stages after the issue (s17 with pv[NP-1])
    // C[nf] = floor(2^24 / (9 nf)), nf = 1..16 (model/divcheck.c), as a table of
    // constants: written as a division of nf, synthesis builds a divider
    function automatic logic [20:0] cdiv(input logic [4:0] nf);
        case (nf)
            5'd1:  cdiv = 21'd1864135;
            5'd2:  cdiv = 21'd932067;
            5'd3:  cdiv = 21'd621378;
            5'd4:  cdiv = 21'd466033;
            5'd5:  cdiv = 21'd372827;
            5'd6:  cdiv = 21'd310689;
            5'd7:  cdiv = 21'd266305;
            5'd8:  cdiv = 21'd233016;
            5'd9:  cdiv = 21'd207126;
            5'd10: cdiv = 21'd186413;
            5'd11: cdiv = 21'd169466;
            5'd12: cdiv = 21'd155344;
            5'd13: cdiv = 21'd143395;
            5'd14: cdiv = 21'd133152;
            5'd15: cdiv = 21'd124275;
            5'd16: cdiv = 21'd116508;
            default: cdiv = 21'd0;
        endcase
    endfunction
    logic [NP:0]          pv;          // valid per stage (mode 1 and mode 2 share the write)
    logic [NP:0][TXW-1:0] ptx;
    logic [NP:0][TYW-1:0] pty;
    always_ff @(posedge clk) begin
        pv[0] <= it_v && mode == 2'd1 && !(rst || pass_start);
        ptx[0] <= it_tx; pty[0] <= it_ty;
        for (int i = 1; i <= NP; i++) begin
            pv[i] <= pv[i-1] && !(rst || pass_start);
            ptx[i] <= ptx[i-1]; pty[i] <= pty[i-1];
        end
    end
    // stage 1: the accumulator read is ar0 / ar1 (one cycle after the issue)
    // stage 2: magnitudes, constants
    logic [2:0][24:0] m2;
    logic [2:0]       sn2;
    logic [20:0]      cc2;
    logic [7:0]       d9_2;
    logic             nz2, rng2;
    always_ff @(posedge clk) begin
        acc_t a;
        logic [31:0] mag;
        a = su_par ? ar1 : ar0;
        rng2 <= 1'b0;
        for (int i = 0; i < 3; i++) begin
            logic signed [31:0] s;
            s = i == 0 ? a.s0 : i == 1 ? a.s1 : a.s2;
            mag = s[31] ? 32'(-s) : 32'(s);
            if (mag > 32'd75497472) rng2 <= 1'b1;
            m2[i] <= 25'(mag >> 2);
            sn2[i] <= s[31];
        end
        cc2  <= cdiv(5'(a.nf));
        d9_2 <= 8'(9 * int'(a.nf));
        nz2  <= a.nf != '0;
    end
    // stages 3-5: e = (m C) >> 24, the product (25 x 21 bits) in three registers (DSP)
    // stage 6: e; stage 7: 9 nf e (22 x 8 bits, DSP); stage 8: correction and sign
    logic [2:0][45:0] pr3, pr4, pr5;
    logic [2:0][21:0] e6, e7;
    logic [2:0][29:0] em7;
    // m, sign, 9 nf, nf != 0, range: index = stage
    logic [7:3][2:0][24:0] mp;
    logic [7:3][2:0]       snp;
    logic [7:3][7:0]       d9p;
    logic [16:3]           nzp, rngp;
    always_ff @(posedge clk) begin
        for (int i = 0; i < 3; i++) begin
            pr3[i] <= 46'(m2[i]) * 46'(cc2);
            pr4[i] <= pr3[i];
            pr5[i] <= pr4[i];
            e6[i]  <= pr5[i][45:24];
            e7[i]  <= e6[i];
            em7[i] <= 30'(e6[i]) * 30'(d9p[6]);
        end
        mp[3] <= m2; snp[3] <= sn2; d9p[3] <= d9_2; nzp[3] <= nz2; rngp[3] <= rng2;
        for (int k = 4; k <= 7; k++) begin mp[k] <= mp[k-1]; snp[k] <= snp[k-1]; d9p[k] <= d9p[k-1]; end
        for (int k = 4; k <= 16; k++) begin nzp[k] <= nzp[k-1]; rngp[k] <= rngp[k-1]; end
    end
    logic signed [22:0] D8, Jx8, Jy8;
    always_ff @(posedge clk) begin
        logic [21:0] e [3];
        for (int i = 0; i < 3; i++)
            e[i] = e7[i] + 22'(30'(mp[7][i]) - em7[i] >= 30'(d9p[7]));
        D8  <= snp[7][0] ? -23'(e[0]) : 23'(e[0]);
        Jx8 <= snp[7][1] ? -23'(e[1]) : 23'(e[1]);
        Jy8 <= snp[7][2] ? -23'(e[2]) : 23'(e[2]);
    end
    // stage 9: Jx +- Jy, the range of the squares
    logic signed [22:0] D9;
    logic signed [17:0] jx9, jy9, ja9, jb9;
    logic               rj9;
    always_ff @(posedge clk) begin
        D9 <= D8; jx9 <= 18'(Jx8); jy9 <= 18'(Jy8);
        ja9 <= 18'(Jx8 + Jy8); jb9 <= 18'(Jx8 - Jy8);
        rj9 <= Jx8 >= 23'sd65536 || Jx8 <= -23'sd65536 || Jy8 >= 23'sd65536 || Jy8 <= -23'sd65536;
    end
    // stages 10-12: squares (18 x 18 bits, three registers; DSP); 3 c.J on the side
    logic signed [35:0] sx10, sy10, sa10, sb10, sx11, sy11, sa11, sb11, sx12, sy12, sa12, sb12;
    logic signed [22:0] D10, D11, D12, D13, D14, D15;
    logic signed [20:0] tx10, ty10, ta10, tb10;          // 3 Jx, 3 Jy, 3 (Jx + Jy), 3 (Jx - Jy)
    logic signed [20:0] tx11, ty11, ta11, tb11, tx12, ty12, ta12, tb12, tx13, ty13, ta13, tb13;
    logic signed [20:0] tx14, ty14, ta14, tb14, tx15, ty15, ta15, tb15;
    logic rj10, rj11, rj12, rj13, rj14, rj15, rj16;
    always_ff @(posedge clk) begin
        sx10 <= jx9 * jx9; sy10 <= jy9 * jy9; sa10 <= ja9 * ja9; sb10 <= jb9 * jb9;
        sx11 <= sx10; sy11 <= sy10; sa11 <= sa10; sb11 <= sb10;
        sx12 <= sx11; sy12 <= sy11; sa12 <= sa11; sb12 <= sb11;
        tx10 <= (21'(jx9) <<< 1) + 21'(jx9); ty10 <= (21'(jy9) <<< 1) + 21'(jy9);
        ta10 <= (21'(ja9) <<< 1) + 21'(ja9); tb10 <= (21'(jb9) <<< 1) + 21'(jb9);
        {tx11, ty11, ta11, tb11} <= {tx10, ty10, ta10, tb10};
        {tx12, ty12, ta12, tb12} <= {tx11, ty11, ta11, tb11};
        {tx13, ty13, ta13, tb13} <= {tx12, ty12, ta12, tb12};
        {tx14, ty14, ta14, tb14} <= {tx13, ty13, ta13, tb13};
        {tx15, ty15, ta15, tb15} <= {tx14, ty14, ta14, tb14};
        D10 <= D9; D11 <= D10; D12 <= D11; D13 <= D12; D14 <= D13; D15 <= D14;
        rj10 <= rj9; rj11 <= rj10; rj12 <= rj11; rj13 <= rj12; rj14 <= rj13; rj15 <= rj14; rj16 <= rj15;
    end
    // stage 13: J.J and 9 (c.J)^2; stage 14: 3 J.J; stage 15: w = 9 (c.J)^2 - 3 J.J
    // for c.J = 0, +-Jx, +-Jy, +-(Jx + Jy), +-(Jx - Jy) (w index 0..4)
    logic signed [41:0] jj13, jj3_14, w15 [5];
    logic signed [41:0] n9_13 [4], n9_14 [4];
    always_ff @(posedge clk) begin
        jj13 <= 42'(sx12) + 42'(sy12);
        n9_13[0] <= (42'(sx12) <<< 3) + 42'(sx12);
        n9_13[1] <= (42'(sy12) <<< 3) + 42'(sy12);
        n9_13[2] <= (42'(sa12) <<< 3) + 42'(sa12);
        n9_13[3] <= (42'(sb12) <<< 3) + 42'(sb12);
        jj3_14 <= (jj13 <<< 1) + jj13;
        n9_14 <= n9_13;
        w15[0] <= -jj3_14;
        for (int i = 0; i < 4; i++) w15[i+1] <= n9_14[i] - jj3_14;
    end
    // stage 16: w >> (E + 1), D + 3 c.J; stage 17: their sum, 0 if nf = 0, 20-bit check
    // q:   0  1    2    3     4     5        6         7         8
    // c.J: 0  Jx   Jy   -Jx   -Jy   Jx+Jy    -Jx+Jy    -Jx-Jy    Jx-Jy
    // w:   0  1    2    1     2     3        4         3         4
    localparam int WI [9] = '{0, 1, 2, 1, 2, 3, 4, 3, 4};
    logic signed [41:0] ws16 [9], dc16 [9];
    sig_t s17;
    logic ovf17, rng17;
    always_ff @(posedge clk) begin
        for (int q = 0; q < 9; q++) begin
            logic signed [41:0] d, t;
            d = 42'(D15);
            case (q)
            0: t = '0;
            1: t = 42'(tx15);
            2: t = 42'(ty15);
            3: t = -42'(tx15);
            4: t = -42'(ty15);
            5: t = 42'(ta15);
            6: t = -42'(tb15);
            7: t = -42'(ta15);
            default: t = 42'(tb15);
            endcase
            dc16[q] <= d + t;
            ws16[q] <= w15[WI[q]] >>> (E + 6'd1);
        end
    end
    always_ff @(posedge clk) begin
        logic signed [41:0] v;
        ovf17 <= 1'b0;
        for (int q = 0; q < 9; q++) begin
            v = nzp[16] ? dc16[q] + ws16[q] : 42'sd0;
            s17[q*20 +: 20] <= 20'(v);
            if (v > 42'sd524287 || v < -42'sd524288) ovf17 <= 1'b1;
        end
        rng17 <= nzp[16] && (rngp[16] || rj16);
    end

    // ------------------------------------------------------------ mode 2: random sigma
    logic [31:0] stq, st;
    always_ff @(posedge clk) stq <= rquo * 32'h2545f491;
    lowbias32 u_st (.clk, .x(stq ^ 32'h5bd1e995), .y(st));
    logic [31:0] rh;
    lowbias32 u_rh (.clk, .x(st ^ it_j), .y(rh));
    localparam int LH = 7;
    logic [LH-1:0] rv;
    logic [LH-1:0][3:0] rq;
    logic [LH-1:0][TXW-1:0] rtx;
    logic [LH-1:0][TYW-1:0] rty;
    always_ff @(posedge clk) begin
        rv[0] <= it_v && mode == 2'd2 && !(rst || pass_start);
        rq[0] <= it_q; rtx[0] <= it_tx; rty[0] <= it_ty;
        for (int i = 1; i < LH; i++) begin
            rv[i] <= rv[i-1] && !(rst || pass_start);
            rq[i] <= rq[i-1]; rtx[i] <= rtx[i-1]; rty[i] <= rty[i-1];
        end
    end
    // nine values of a tile collected, q = 0 first
    sig_t r_s;
    logic r_w;
    logic [TXW-1:0] r_tx;
    logic [TYW-1:0] r_ty;
    always_ff @(posedge clk) begin
        r_w <= 1'b0;
        if (rv[LH-1]) begin
            r_s[rq[LH-1]*20 +: 20] <= 20'(32'(rh & 32'd2047) - 32'd1024);
            if (rq[LH-1] == 4'd8) begin r_w <= 1'b1; r_tx <= rtx[LH-1]; r_ty <= rty[LH-1]; end
        end
        if (rst || pass_start) r_w <= 1'b0;
    end

    // ------------------------------------------------------------ write and link
    always_ff @(posedge clk) begin
        wr_v <= (pv[NP-1] || r_w) && !(rst || pass_start);
        wr_a <= r_w ? {r_ty, r_tx} : {pty[NP-1], ptx[NP-1]};
        wr_d <= r_w ? r_s : s17;
        if (rst) err <= 1'b0;
        else if (pv[NP-1] && (ovf17 || rng17)) err <= 1'b1;
    end
`ifdef REF_DEBUG
    always_ff @(posedge clk) begin
        if (wr_v) $display("REF wr bank %0d ty %0d tx %0d s0 %0d", bnew, wr_a[TW-1:TXW], wr_a[TXW-1:0], $signed(wr_d[19:0]));
        if (rq_push) $display("REF row ready ty %0d par %0d", f2_ty, f2_par);
        if (rq_pop) $display("REF pop ty %0d refresh %0d mode %0d", rq_d[TYW-1:0], refresh, mode);
    end
`endif
    logic [TYW-1:0] wr_ty;
    assign wr_ty = wr_a[TW-1:TXW];
    assign lk_first = wr_v && wr_ty == '0;
    assign lk_last  = wr_v && 16'(wr_ty) == ntr - 1;
    assign lk_tx    = wr_a[TXW-1:0];
    assign lk_bank  = bnew;
    assign lk_d     = wr_d;

    assign busy = sum_v || (|cv) || f_v || f2_v || !rq_e || it_act || it_v || (|pv) || (|rv) || r_w || wr_v;
endmodule
