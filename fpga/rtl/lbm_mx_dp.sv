// Datapath of a unit with the cell-block storage of CCS (D2Q9,
// shifting on); bit-exact with sim_step_mx of model/lbmref.c.
//
// The window holds unpacked records: k_q (18-bit two's complement) in
// bits [18q +: 18], solid flag in bit 162, and for a solid cell its wall id
// in bits [1:0] (0 at rest, 1 the moving wall of the case).
//
//   S1  streaming: kin_q = k_q of the source, or from a solid source the
//       cell's own k_opp plus the wall term mwk1_q (wall 1) or 0
//   S2  targets t0 = sum a_q kin_q, t1 = sum a_q cx_q kin_q, t2 likewise
//       (a = 16, 4, 1), exact; kin_q -> FP32 kin_q 2^-E (exact)
//       fp_mul by R(w_q) -> h_q, the FP32 collision (lbm_dp, as for FP32
//       storage, the streaming already done: nbs = 0)
//       fp_mul by 1/w_q (2.25, 9, 36, exact constants) -> g_q
//   SF  the body force: t1 += 2 ((Fx18 >> 24) + (frac < Fx18[23:0])), t2
//       likewise with Fy18, frac = bits 72..95 of the cell's random bits
//       lbmx_enc (F fractional bits, NC flip candidates, dither r_q = bits
//       8q..8q+7) -> packed word
//   SO  output record: fluid = word (bit 255 = 0), solid = bit 255 and the
//       wall id
// Random bits: r_j = lowbias32(st ^ (3 cidx + j)), j = 0..2, st the hash of
// the step number (lbm_cu), cidx the cell's index in the whole lattice.
// enc_err: sticky, a fluid cell did not fit the encoder (the model then
// keeps the nearest integers; it never happened in the six cases).
//
// REF = 1 (tile reference): the encoder is
// lbmx_enc_off, which stores the residuals n_q = k_q - sig_q of the cell's
// tile. in_tile (the tile address of the centre cell, with in_valid) comes
// out on sig_ra SIG_RL + 4 cycles before the encoder takes the cell; the
// unit returns sigma_enc of that tile on sig_rd SIG_RL cycles after sig_ra,
// and four stages here add up T(sig) (the targets of sig). out_n (the
// residuals) and out_t (T(sig)) leave with out_rec, for the tile sums: the
// moments of the full k are those of n plus T(sig).
module lbm_mx_dp
    import lbm_lat_pkg::*;
#(
    parameter int F    = 8,
    parameter int NC   = 0,
    parameter int PIPE = 1,
    parameter int REF  = 0,
    parameter int TW   = 16,          // tile address bits (REF = 1)
    parameter int SIG_RL = 2,         // read latency of sig_rd after sig_ra
    localparam int LATENCY = 2 + 8 + DP_LATENCY + 8 + 1 + ENC_LAT + 1
) (
    input  logic               clk,
    input  logic               rst,
    input  logic               in_valid,
    input  logic               in_solid,
    input  logic [1:0]         in_wid,
    input  logic [8:0][17:0]   ctr,          // k_q of the centre cell
    input  logic [8:0][17:0]   nb,           // k_q of the cell at x - c_q
    input  logic [8:0]         nbs,          // that cell is solid
    input  logic [8:0][1:0]    nwid,         // and its wall id
    input  logic [31:0]        cidx,         // index of the centre cell in the lattice
    input  logic [31:0]        st,           // hash of the step number
    input  logic [5:0]         E,
    input  logic [8:0][19:0]   mwk1,         // wall terms of wall 1
    input  logic [47:0]        Fx18, Fy18,   // 18 F 2^E with 24 fractional bits
    input  logic [31:0]        om, cs,
    input  logic [1:0][31:0]   halfF, Fc,
    input  logic [8:0][31:0]   cF,
    output logic               out_valid,
    output logic [255:0]       out_rec,
    output logic               enc_err,
    // tile reference (REF = 1)
    input  logic [TW-1:0]      in_tile,
    output logic [TW-1:0]      sig_ra,
    input  logic [8:0][19:0]   sig_rd,
    output logic [8:0][17:0]   out_n,
    output logic [2:0][27:0]   out_t
);
    localparam int OPP [9] = '{0, 3, 4, 1, 2, 7, 8, 5, 6};
    localparam int A36 [9] = '{16, 4, 4, 4, 4, 1, 1, 1, 1};
    // FP32 R(w_q) and 1/w_q
    localparam logic [31:0] WF [9] = '{32'h3EE38E39, 32'h3DE38E39, 32'h3DE38E39, 32'h3DE38E39,
        32'h3DE38E39, 32'h3CE38E39, 32'h3CE38E39, 32'h3CE38E39, 32'h3CE38E39};
    localparam logic [31:0] IW [9] = '{32'h40100000, 32'h41100000, 32'h41100000, 32'h41100000,
        32'h41100000, 32'h42100000, 32'h42100000, 32'h42100000, 32'h42100000};
    localparam int LH = 7;                  // lowbias32 latency
    // lbmx_enc: twelve register stages and PIPE output registers (its header
    // says 13 + PIPE; the stages counted in the source give 12 + PIPE)
    localparam int ENC_LAT = 12 + PIPE;
    localparam int L_T = 8 + DP_LATENCY + 8;           // S2 -> SF
    localparam int L_R = 1 + L_T - LH;                 // S1 hash out -> SF

    // ---- S1: streaming in integers
    logic signed [19:0] kin [9];
    logic v1, s1;
    logic [1:0] wid1;
    always_ff @(posedge clk) begin
        v1 <= in_valid; s1 <= in_solid; wid1 <= in_wid;
        for (int q = 0; q < 9; q++)
            kin[q] <= nbs[q] ? 20'($signed(ctr[OPP[q]])) + (nwid[q] == 2'd1 ? $signed(mwk1[q]) : 20'sd0)
                             : 20'($signed(nb[q]));
    end

`ifdef MX_DEBUG
    always_ff @(posedge clk) if (v1 && cidx1 == `MX_DEBUG) begin
        $write("S1 cidx %0d kin", cidx1);
        for (int q = 0; q < 9; q++) $write(" %0d", kin[q]);
        $write("\n");
    end
    logic [31:0] dbg_c [$];
    always_ff @(posedge clk) begin
        if (v1) dbg_c.push_back(cidx1);
        if (v6) begin
            if (dbg_c[0] == `MX_DEBUG) begin
                $write("SF cidx %0d t %0d %0d %0d g", dbg_c[0], $signed(t6[27:0]), $signed(t6[55:28]), $signed(t6[83:56]));
                for (int q = 0; q < 9; q++) $write(" %08x", g6[q]);
                $write(" r %h\n", r6);
            end
            void'(dbg_c.pop_front());
        end
    end
`endif
    // ---- S2: targets, int -> FP32 on the step
    logic signed [27:0] t0_2, t1_2, t2_2;
    logic [8:0][31:0] f2;
    logic v2, s2;
    logic [1:0] wid2;
    always_ff @(posedge clk) begin
        logic signed [27:0] a0, a1, a2;
        a0 = '0; a1 = '0; a2 = '0;
        for (int q = 0; q < 9; q++) begin
            a0 = a0 + 28'(A36[q]) * 28'(kin[q]);
            if (CX[q] > 0) a1 = a1 + 28'(A36[q]) * 28'(kin[q]);
            if (CX[q] < 0) a1 = a1 - 28'(A36[q]) * 28'(kin[q]);
            if (CY[q] > 0) a2 = a2 + 28'(A36[q]) * 28'(kin[q]);
            if (CY[q] < 0) a2 = a2 - 28'(A36[q]) * 28'(kin[q]);
        end
        t0_2 <= a0; t1_2 <= a1; t2_2 <= a2;
        v2 <= v1; s2 <= s1; wid2 <= wid1;
        for (int q = 0; q < 9; q++) f2[q] <= int_to_fp(kin[q], E);
    end

    // exact for |v| < 2^24: sign, exponent 127 + msb - E, the bits below the msb
    function automatic logic [31:0] int_to_fp(input logic signed [19:0] v, input logic [5:0] e);
        logic [19:0] m;
        int p;
        logic [22:0] fr;
        if (v == 0) return 32'd0;
        m = v[19] ? 20'(-v) : 20'(v);
        p = 0;
        for (int b = 0; b < 20; b++) if (m[b]) p = b;
        fr = 23'(({3'b0, m} << (23 - p)));
        return {v[19], 8'(127 + p - int'(e)), fr};
    endfunction

    // ---- decode h_q = R(kin 2^-E * R(w))
    logic [8:0][31:0] h;
    for (genvar q = 0; q < 9; q++) begin : g_dec
        fp_mul u_m (.clk, .a(f2[q]), .b(WF[q]), .y(h[q]));
    end
    logic v3, s3;
    logic [1:0] wid3;
    delay #(.W(4), .D(8)) u_d3 (.clk, .d({v2, s2, wid2}), .q({v3, s3, wid3}));

    // ---- collision (FP32 datapath of the generator, streaming bypassed)
    logic dpv;
    logic [RECW-1:0] dpo;
    lbm_dp #(.RECW(RECW), .SW(SW)) u_dp (
        .clk, .in_valid(v3), .in_solid(s3), .in_rec('0), .ctr('0), .nb(h), .nbs('0),
        .om, .cs, .halfF, .Fc, .cF, .out_valid(dpv), .out_rec(dpo));
    logic s4;
    logic [1:0] wid4;
    delay #(.W(3), .D(DP_LATENCY)) u_d4 (.clk, .d({s3, wid3}), .q({s4, wid4}));

    // ---- g_q = R(out_q / w_q)
    logic [8:0][31:0] g5;
    for (genvar q = 0; q < 9; q++) begin : g_inv
        fp_mul u_m (.clk, .a(dpo[q*32 +: 32]), .b(IW[q]), .y(g5[q]));
    end
    logic v5, s5;
    logic [1:0] wid5;
    delay #(.W(4), .D(8)) u_d5 (.clk, .d({dpv, s4, wid4}), .q({v5, s5, wid5}));

    // ---- random bits (from S1) and targets (from S2), aligned with g5
    logic [31:0] cidx1;
    always_ff @(posedge clk) cidx1 <= cidx;
    logic [2:0][31:0] rb, rb5;
    for (genvar j = 0; j < 3; j++) begin : g_hash
        lowbias32 u_h (.clk, .x(st ^ (32'd3 * cidx1 + 32'(j))), .y(rb[j]));
    end
    delay #(.W(96), .D(L_R)) u_dr (.clk, .d(rb), .q(rb5));
    logic signed [27:0] t0_5, t1_5, t2_5;
    delay #(.W(84), .D(L_T)) u_dt (.clk, .d({t0_2, t1_2, t2_2}), .q({t0_5, t1_5, t2_5}));

    // ---- SF: body force on the momentum targets
    function automatic logic signed [27:0] force2(input logic [47:0] f, input logic [23:0] fr);
        logic signed [47:0] ip;
        ip = $signed(f) >>> 24;
        return 28'(2 * (ip + (fr < f[23:0] ? 48'sd1 : 48'sd0)));
    endfunction
    logic [8:0][31:0] g6;
    logic [3*28-1:0] t6;
    logic [9*F-1:0] r6;
    logic v6, s6;
    logic [1:0] wid6;
    always_ff @(posedge clk) begin
        logic [23:0] fr;
        fr = rb5[2][31:8];
        g6 <= g5;
        t6 <= {t2_5 + force2(Fy18, fr), t1_5 + force2(Fx18, fr), t0_5};
        for (int q = 0; q < 9; q++) r6[q*F +: F] <= F'(rb5[q / 4] >> (8 * (q % 4)));
        v6 <= v5; s6 <= s5; wid6 <= wid5;
    end

    // ---- encoder
    logic [165:0] word;
    logic [9*18-1:0] kres;
    logic ok;
    logic [3*28-1:0] t7s;
    if (REF != 0) begin : g_ref
        // tile of the cell: in at S0, sig_ra SIG_RL + TST cycles before S6
        localparam int LS6 = 2 + 8 + DP_LATENCY + 8 + 1;   // in_valid -> v6
        localparam int TST = 4;                            // stages of T(sig)
        delay #(.W(TW), .D(LS6 - SIG_RL - TST)) u_dta (.clk, .d(in_tile), .q(sig_ra));
        // T(sig), two operands per add: T0 = 16 s0 + 4 (s1 + s2 + s3 + s4) +
        // (s5 + s6 + s7 + s8); c_x: 4 (s1 - s3) + (s5 - s6) - (s7 - s8);
        // c_y: 4 (s2 - s4) + (s5 + s6) - (s7 + s8)
        logic signed [27:0] s0a, p12, p34, p56, p78, d13, d24, d56, d78;
        logic signed [27:0] s0b, q0b, xb, z1b, z2b, d13b, d24b;
        logic signed [27:0] ac, xc, t1c, t2c;
        logic [8:0][19:0] sg_a, sg_b, sg_c, sg6;
        logic [2:0][27:0] ts6;
        always_ff @(posedge clk) begin
            logic signed [27:0] s [9];
            for (int q = 0; q < 9; q++) s[q] = 28'($signed(sig_rd[q]));
            s0a <= s[0]; p12 <= s[1] + s[2]; p34 <= s[3] + s[4]; p56 <= s[5] + s[6]; p78 <= s[7] + s[8];
            d13 <= s[1] - s[3]; d24 <= s[2] - s[4]; d56 <= s[5] - s[6]; d78 <= s[7] - s[8];
            s0b <= s0a; q0b <= p12 + p34; xb <= p56 + p78; z1b <= d56 - d78; z2b <= p56 - p78;
            d13b <= d13; d24b <= d24;
            ac <= (s0b <<< 4) + (q0b <<< 2); xc <= xb;
            t1c <= (d13b <<< 2) + z1b; t2c <= (d24b <<< 2) + z2b;
            ts6 <= {t2c, t1c, ac + xc};
            sg_a <= sig_rd; sg_b <= sg_a; sg_c <= sg_b; sg6 <= sg_c;
        end
        lbmx_enc_off #(.F(F), .NC(NC), .PIPE(PIPE)) u_enc (
            .clk, .g(g6), .E, .t(t6), .r(r6), .sig(sg6), .tsig(ts6), .word, .out_k(kres), .ok);
        delay #(.W(84), .D(ENC_LAT)) u_d7t (.clk, .d(ts6), .q(t7s));
    end else begin : g_noref
        lbmx_enc #(.F(F), .NC(NC), .PIPE(PIPE)) u_enc (
            .clk, .g(g6), .E, .t(t6), .r(r6), .word, .out_k(kres), .ok);
        assign sig_ra = '0;
        assign t7s = '0;
    end
    logic v7, s7;
    logic [1:0] wid7;
    delay #(.W(4), .D(ENC_LAT)) u_d7 (.clk, .d({v6, s6, wid6}), .q({v7, s7, wid7}));

    // ---- SO: output record
    always_ff @(posedge clk) begin
        out_valid <= v7;
        out_rec <= s7 ? {1'b1, 253'd0, wid7} : {90'd0, word};
        if (rst) enc_err <= 1'b0;
        else if (v7 && !s7 && !ok) enc_err <= 1'b1;
    end
    if (REF != 0) begin : g_refo
        always_ff @(posedge clk) begin
            out_n <= kres;
            out_t <= t7s;
        end
    end else begin : g_norefo
        assign out_n = '0;
        assign out_t = '0;
    end
endmodule

// lowbias32 (x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b;
// x ^= x >> 16), pipelined, latency 7.
module lowbias32 (
    input  logic        clk,
    input  logic [31:0] x,
    output logic [31:0] y
);
    logic [31:0] a, m1a, m1, b, m2a, m2;
    always_ff @(posedge clk) begin
        a   <= x ^ (x >> 16);
        m1a <= a * 32'h7feb352d;
        m1  <= m1a;
        b   <= m1 ^ (m1 >> 15);
        m2a <= b * 32'h846ca68b;
        m2  <= m2a;
        y   <= m2 ^ (m2 >> 16);
    end
endmodule
