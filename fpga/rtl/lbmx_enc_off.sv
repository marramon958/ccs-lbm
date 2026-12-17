// lbmx_enc (rtl/mx/lbmx_enc.sv, unchanged there) with an integer offset per direction, the tile reference
// sigma. Bit-exact with hw_enc_round_off of model/lbmref.c: sigma 2^F is
// subtracted from y after the conversion to fixed point (and the dither),
// and T(sigma) = (sum a_q sig_q, sum a_q c_qx sig_q, sum a_q c_qy sig_q)
// from the targets; the rounding, the width, the tag and the packing then
// work on the residuals n_q = k_q - sig_q with no change. With sig = 0 and
// tsig = 0 the bits are those of lbmx_enc: y has one more integer bit (YI =
// 21, room for sig 2^F) and the targets are carried on RW bits, but the
// overflow test of the input stays the one of lbmx_enc (YI = 20) and no value
// that lbmx_enc computes changes.
// Encoder of the CCS fixed-step cell block with the hardware form of the
// constrained rounding; bit-exact with hw_enc_round + hw_pack (hw/hw_ref.c).
//   g     nine FP32 g_q = h_q / w_q after the collision
//   E     common step 2^-E
//   t     targets 36 rho', 36 jx, 36 jy in units of the step (equal parity)
//   r     F-bit dither words (2^(F-1) each when the dither is off)
//   sig   nine 20-bit two's complement offsets (sigma of the cell's tile)
//   tsig  T(sigma), three 28-bit two's complement sums (with g)
//   word  packed cell of the residuals; ok = 0 if they do not fit in 18 bits
//   out_k the residuals n_q
// F fractional bits, NC flip candidates (2^NC combinations in parallel).
// Fully pipelined, one cell per cycle; latency 12 + PIPE cycles (as lbmx_enc).
module lbmx_enc_off #(
    parameter int F    = 8,
    parameter int NC   = 2,
    parameter int PIPE = 0
) (
    input  logic                 clk,
    input  logic [9*32-1:0]      g,
    input  logic [5:0]           E,
    input  logic [3*28-1:0]      t,
    input  logic [9*F-1:0]       r,
    input  logic [9*20-1:0]      sig,
    input  logic [3*28-1:0]      tsig,
    output logic [165:0]         word,
    output logic [9*18-1:0]      out_k,
    output logic                 ok
);
    localparam int YIO  = 20;              // integer bits of y in lbmx_enc (overflow test)
    localparam int YI   = 21;              // integer bits of y (with sign), room for sig 2^F
    localparam int YW   = YI + F;
    localparam int RW   = 31;              // residual moments and diagonal k
    localparam int BW   = RW + F + 2;      // b datapath
    localparam int DW   = 7 + F + 1;       // clamped differences (with sign)
    localparam int SW   = 2 * DW;          // one square
    localparam int CW   = SW + 4;          // cost (sum of 9 squares)
    localparam int NCMB = 1 << NC;
    localparam longint ONE  = 64'sd1 <<< F;
    localparam longint HALF = ONE >>> 1;
    localparam longint THR  = (35 * ONE + 50) / 100;   // floor(0.35 * 2^F + 0.5)
    localparam longint DLIM = (64'sd1 <<< (7 + F)) - 1;
    localparam longint KLIM = (64'sd1 <<< 17) - 1;
    localparam int     SAOV = YIO + F - 2 - 23;         // sa >= SAOV: |y0| >= 2^(YIO+F-2)
    localparam int A36 [5] = '{16, 4, 4, 4, 4};

    function automatic logic signed [DW-1:0] clampd(input logic signed [BW+7:0] x);
        if (x > DLIM) return DW'(DLIM);
        if (x < -DLIM) return DW'(-DLIM);
        return DW'(x);
    endfunction

`include "lbmx_fp.svh"

    // ======== stage 0a: FP32 -> magnitude on the step 2^-(E+F) and rounding bits
    logic [25:0] u_c [9];
    logic        ip_c [9], in_c [9], sg_c [9];
    logic        ovf_c;
    always_comb begin
        logic [7:0] ex;
        logic [23:0] mt;
        logic signed [10:0] sa;
        logic [25:0] qgs;
        ovf_c = 1'b0;
        for (int q = 0; q < 9; q++) begin
            ex = g[q*32+23 +: 8];
            mt = {1'b1, g[q*32 +: 23]};
            sa = $signed({3'b0, ex}) - 11'sd127 + $signed({5'b0, E}) + 11'(F - 23);
            sg_c[q] = g[q*32+31];
            u_c[q] = '0; ip_c[q] = 1'b0; in_c[q] = 1'b0; qgs = '0;
            if (ex != 0) begin
                if (sa >= 11'(SAOV)) ovf_c = 1'b1;
                else if (sa >= 0) u_c[q] = 26'(mt) << sa[1:0];
                else begin
                    qgs = rsh(mt, 10'(-sa));
                    u_c[q] = 26'(qgs[25:2]);
                    ip_c[q] = qgs[1];                 // round half up, positive
                    in_c[q] = qgs[1] & qgs[0];        // round half up, negative
                end
            end
        end
    end
    logic [25:0] u0 [9];
    logic        ip0 [9], in0 [9], sg0 [9], ovf0;
    // the dither, the half and the offset in one term: r - 2^(F-1) - sig 2^F
    // (|r - 2^(F-1)| < 2^F: a sign extension below sig 2^F, no carry chain)
    logic signed [YW-1:0] off0 [9];
    logic signed [27:0] t0 [3], ts0 [3];
    always_ff @(posedge clk) begin
        u0 <= u_c; ip0 <= ip_c; in0 <= in_c; sg0 <= sg_c; ovf0 <= ovf_c;
        for (int i = 0; i < 3; i++) t0[i] <= t[i*28 +: 28];
        for (int i = 0; i < 3; i++) ts0[i] <= tsig[i*28 +: 28];
        for (int q = 0; q < 9; q++) begin
            logic signed [YW-1:0] rr, ss;
            rr = YW'($signed({1'b0, r[q*F +: F]}));
            ss = YW'($signed(sig[q*20 +: 20]));
            off0[q] <= rr - YW'(HALF) - (ss <<< F);
        end
    end

    // ======== stage 0b: signed fixed point plus dither, minus sig 2^F (off0);
    // targets minus T(sig)
    logic signed [YW-1:0] y_c [9];
    always_comb begin
        logic signed [YW+1:0] y0;
        for (int q = 0; q < 9; q++) begin
            y0 = sg0[q] ? -(YW+2)'(u0[q] + 26'(in0[q])) : (YW+2)'(u0[q] + 26'(ip0[q]));
            y_c[q] = YW'(y0 + (YW+2)'(off0[q]));
        end
    end
    logic signed [YW-1:0] y1 [9];
    logic ovf1;
    logic signed [RW-1:0] t1 [3];
    always_ff @(posedge clk) begin
        y1 <= y_c; ovf1 <= ovf0;
        for (int i = 0; i < 3; i++) t1[i] <= RW'(t0[i]) - RW'(ts0[i]);
    end

    // ======== stage 1: nearest, alternative, distance to 1/2; axis differences
    logic signed [YI:0]   rn_c [5], alt_c [5];
    logic [F-1:0]         d_c [5];
    logic                 el_c [5];
    logic signed [DW-1:0] e1_c [5], e2_c [5];
    always_comb begin
        logic signed [YI:0] fl;
        logic [F-1:0] fr;
        logic up;
        logic signed [F+1:0] dup, ddn;
        for (int q = 0; q < 5; q++) begin
            fl = (YI+1)'(y1[q] >>> F);
            rn_c[q] = (YI+1)'(((YW+1)'(y1[q]) + (YW+1)'(HALF)) >>> F);
            alt_c[q] = (rn_c[q] == fl) ? rn_c[q] + 1 : rn_c[q] - 1;
            fr = y1[q][F-1:0];
            d_c[q] = (fr > F'(HALF)) ? fr - F'(HALF) : F'(HALF) - fr;
            el_c[q] = (BW+8)'(d_c[q]) < (BW+8)'(THR);
            // k 2^F - y is 2^F - fr (k = floor + 1) or -fr (k = floor): F+1 bits,
            // and a <= 16 keeps a (k 2^F - y) inside the clamp, so no wide subtraction
            up = fr >= F'(HALF);
            dup = (F+2)'(ONE) - (F+2)'(fr);
            ddn = -(F+2)'(fr);
            e1_c[q] = DW'($signed(up ? dup : ddn) * $signed(6'(A36[q])));
            e2_c[q] = DW'($signed(up ? ddn : dup) * $signed(6'(A36[q])));
        end
    end
    logic signed [YI:0]   rn2 [5], alt2 [5];
    logic [F-1:0]         d2 [5];
    logic                 el2 [5];
    logic signed [DW-1:0] e1_2 [5], e2_2 [5];
    logic signed [YW-1:0] yd2 [4];
    logic ovf2;
    logic signed [RW-1:0] t2 [3];
    always_ff @(posedge clk) begin
        rn2 <= rn_c; alt2 <= alt_c; d2 <= d_c; el2 <= el_c; e1_2 <= e1_c; e2_2 <= e2_c;
        for (int i = 0; i < 4; i++) yd2[i] <= y1[5 + i];
        ovf2 <= ovf1; t2 <= t1;
    end

    // ======== stage 2: ranks of the candidates; squares of the axis differences
    logic [2:0]    rank_c [5];
    logic [SW-1:0] ca_rn_c [5], ca_alt_c [5];
    always_comb begin
        for (int q = 0; q < 5; q++) begin
            rank_c[q] = '0;
            for (int j = 0; j < 5; j++)
                if (j != q && el2[j] && (d2[j] < d2[q] || (d2[j] == d2[q] && j < q))) rank_c[q] = rank_c[q] + 1;
            ca_rn_c[q] = SW'(e1_2[q] * e1_2[q]);
            ca_alt_c[q] = SW'(e2_2[q] * e2_2[q]);
        end
    end
    logic signed [YI:0]   rn3 [5], alt3 [5];
    logic                 el3 [5];
    logic [2:0]           rank3 [5];
    logic [SW-1:0]        ca_rn3 [5], ca_alt3 [5];
    logic signed [YW-1:0] yd3 [4];
    logic ovf3;
    logic signed [RW-1:0] t3 [3];
    always_ff @(posedge clk) begin
        rn3 <= rn2; alt3 <= alt2; el3 <= el2; rank3 <= rank_c; ca_rn3 <= ca_rn_c; ca_alt3 <= ca_alt_c;
        yd3 <= yd2; ovf3 <= ovf2; t3 <= t2;
    end

    // ======== stage 3a: per combination, axis choice, axis cost, moments R0..R2
    logic signed [RW-1:0] kax_c [NCMB][5];
    logic signed [RW-1:0] R_c [NCMB][3];
    logic [CW-1:0]        cax_c [NCMB];
    always_comb begin
        logic signed [RW-1:0] kk [5];
        logic flip;
        for (int m = 0; m < NCMB; m++) begin
            cax_c[m] = '0;
            for (int q = 0; q < 5; q++) begin
                flip = el3[q] && rank3[q] < NC && m[rank3[q]];
                kk[q] = flip ? RW'(alt3[q]) : RW'(rn3[q]);
                cax_c[m] = cax_c[m] + (flip ? CW'(ca_alt3[q]) : CW'(ca_rn3[q]));
                kax_c[m][q] = kk[q];
            end
            R_c[m][0] = RW'(t3[0]) - ((kk[0] <<< 4) + ((kk[1] + kk[2] + kk[3] + kk[4]) <<< 2));
            R_c[m][1] = RW'(t3[1]) - ((kk[1] - kk[3]) <<< 2);
            R_c[m][2] = RW'(t3[2]) - ((kk[2] - kk[4]) <<< 2);
        end
    end
    logic signed [RW-1:0] kax3b [NCMB][5];
    logic signed [RW-1:0] R3b [NCMB][3];
    logic [CW-1:0]        cax3b [NCMB];
    logic signed [YW-1:0] yd3b [4];
    logic ovf3b;
    always_ff @(posedge clk) begin
        kax3b <= kax_c; R3b <= R_c; cax3b <= cax_c; yd3b <= yd3; ovf3b <= ovf3;
    end

    // ======== stage 3b: P, Qv, Rr (exact halves) and b_i
    logic signed [RW-1:0] P_c [NCMB], Qv_c [NCMB], Rr_c [NCMB];
    logic signed [BW-1:0] b_c [NCMB][4];
    always_comb begin
        for (int m = 0; m < NCMB; m++) begin
            P_c[m]  = (R3b[m][0] + R3b[m][1]) >>> 1;
            Qv_c[m] = (R3b[m][0] + R3b[m][2]) >>> 1;
            Rr_c[m] = (R3b[m][0] - R3b[m][1]) >>> 1;
            b_c[m][0] = BW'(yd3b[0]);
            b_c[m][1] = (BW'(Qv_c[m]) <<< F) - BW'(yd3b[1]);
            b_c[m][2] = BW'(yd3b[2]) - (BW'(Rr_c[m] - Qv_c[m]) <<< F);
            b_c[m][3] = (BW'(P_c[m]) <<< F) - BW'(yd3b[3]);
        end
    end
    logic signed [RW-1:0] kax4 [NCMB][5];
    logic signed [RW-1:0] P4 [NCMB], Qv4 [NCMB], Rr4 [NCMB];
    logic signed [BW-1:0] b4 [NCMB][4];
    logic [CW-1:0]        cax4 [NCMB];
    logic ovf4;
    always_ff @(posedge clk) begin
        kax4 <= kax3b; P4 <= P_c; Qv4 <= Qv_c; Rr4 <= Rr_c; b4 <= b_c; cax4 <= cax3b; ovf4 <= ovf3b;
    end

    // ======== stage 4a: p = round_half_up(mean b); diagonal k
    logic signed [RW-1:0] kd_c [NCMB][4];
    logic signed [RW-1:0] p_c [NCMB];
    always_comb begin
        logic signed [BW-1:0] bsum;
        for (int m = 0; m < NCMB; m++) begin
            bsum = b4[m][0] + b4[m][1] + b4[m][2] + b4[m][3] + (BW'(2) <<< F);
            p_c[m] = RW'(bsum >>> (F + 2));
            kd_c[m][0] = p_c[m];
            kd_c[m][1] = Qv4[m] - p_c[m];
            kd_c[m][2] = Rr4[m] - Qv4[m] + p_c[m];
            kd_c[m][3] = P4[m] - p_c[m];
        end
    end
    logic signed [RW-1:0] kax4b [NCMB][5], kd4b [NCMB][4], p4b [NCMB];
    logic signed [BW-1:0] b4b [NCMB][4];
    logic [CW-1:0]        cax4b [NCMB];
    logic ovf4b;
    always_ff @(posedge clk) begin
        kax4b <= kax4; kd4b <= kd_c; p4b <= p_c; b4b <= b4; cax4b <= cax4; ovf4b <= ovf4;
    end

    // ======== stage 4b: clamped diagonal differences; 18-bit range check
    logic signed [DW-1:0] ed_c [NCMB][4];
    logic                 okc_c [NCMB];
    always_comb begin
        for (int m = 0; m < NCMB; m++) begin
            okc_c[m] = 1'b1;
            for (int i = 0; i < 4; i++) begin
                ed_c[m][i] = clampd((BW+8)'((BW'(p4b[m]) <<< F) - b4b[m][i]));
                if (kd4b[m][i] > RW'(KLIM) || kd4b[m][i] < -RW'(KLIM)) okc_c[m] = 1'b0;
            end
            for (int q = 0; q < 5; q++)
                if (kax4b[m][q] > RW'(KLIM) || kax4b[m][q] < -RW'(KLIM)) okc_c[m] = 1'b0;
        end
    end
    logic signed [17:0]   k5 [NCMB][9];
    logic signed [DW-1:0] ed5 [NCMB][4];
    logic [CW-1:0]        cax5 [NCMB];
    logic                 okc5 [NCMB];
    logic ovf5;
    always_ff @(posedge clk) begin
        for (int m = 0; m < NCMB; m++) begin
            for (int q = 0; q < 5; q++) k5[m][q] <= kax4b[m][q][17:0];
            for (int i = 0; i < 4; i++) k5[m][5 + i] <= kd4b[m][i][17:0];
        end
        ed5 <= ed_c; cax5 <= cax4b; okc5 <= okc_c; ovf5 <= ovf4b;
    end

    // ======== stage 5a: squares of the diagonal differences
    logic [SW-1:0] sq_c [NCMB][4];
    always_comb
        for (int m = 0; m < NCMB; m++)
            for (int i = 0; i < 4; i++) sq_c[m][i] = SW'(ed5[m][i] * ed5[m][i]);
    logic signed [17:0] k5b [NCMB][9];
    logic [SW-1:0]      sq5b [NCMB][4];
    logic [CW-1:0]      cax5b [NCMB];
    logic               okc5b [NCMB];
    logic ovf5b;
    always_ff @(posedge clk) begin
        k5b <= k5; sq5b <= sq_c; cax5b <= cax5; okc5b <= okc5; ovf5b <= ovf5;
    end

    // ======== stage 5b: total cost per combination (adder tree)
    logic [CW-1:0] cost_c [NCMB];
    always_comb
        for (int m = 0; m < NCMB; m++)
            cost_c[m] = (cax5b[m] + CW'(sq5b[m][0])) + (CW'(sq5b[m][1]) + CW'(sq5b[m][2])) + CW'(sq5b[m][3]);
    logic signed [17:0] k6 [NCMB][9];
    logic [CW-1:0]      cost6 [NCMB];
    logic               okc6 [NCMB];
    logic ovf6;
    always_ff @(posedge clk) begin
        k6 <= k5b; cost6 <= cost_c; okc6 <= okc5b; ovf6 <= ovf5b;
    end

    // ======== stage 6: first minimum among the fitting combinations, as a
    // tree of pairs (the lower index wins ties, as in the sequential search)
    logic signed [17:0] kb_c [9];
    logic               found_c;
    always_comb begin
        logic [CW-1:0] c [NCMB];
        logic          v [NCMB];
        logic [NC:0]   ix [NCMB];
        int n;
        for (int m = 0; m < NCMB; m++) begin c[m] = cost6[m]; v[m] = okc6[m]; ix[m] = (NC+1)'(m); end
        n = NCMB;
        while (n > 1) begin
            for (int i = 0; i < n / 2; i++) begin
                if (v[2*i] && (!v[2*i+1] || c[2*i] <= c[2*i+1])) begin
                    c[i] = c[2*i]; v[i] = v[2*i]; ix[i] = ix[2*i];
                end else begin
                    c[i] = c[2*i+1]; v[i] = v[2*i+1]; ix[i] = ix[2*i+1];
                end
            end
            n = n / 2;
        end
        found_c = v[0];
        for (int q = 0; q < 9; q++) kb_c[q] = k6[ix[0][NC > 0 ? NC-1 : 0:0]][q];
    end
    logic signed [17:0] kb7 [9];
    logic ok7;
    always_ff @(posedge clk) begin kb7 <= kb_c; ok7 <= found_c & ~ovf6; end

    // ======== stage 7: width. |k| <= 2^(w-1) - 1 for all q  <=>  no bit at or
    // above w - 1 in the OR of the nine magnitudes (no chain of comparisons)
    logic [3:0] tag_c;
    always_comb begin
        logic [17:0] a, aor;
        aor = '0;
        for (int q = 0; q < 9; q++) begin
            a = kb7[q][17] ? 18'(-kb7[q]) : 18'(kb7[q]);
            aor = aor | a;
        end
        tag_c = 4'd0;
        for (int b = 3; b < 17; b++) if (aor[b]) tag_c = 4'(b - 2);
        if (aor[17]) tag_c = 4'd14;
    end
    logic signed [17:0] kb8 [9];
    logic [3:0] tag8;
    logic ok8;
    always_ff @(posedge clk) begin kb8 <= kb7; tag8 <= tag_c; ok8 <= ok7; end

    // ======== stage 8: packing (one candidate word per width, selected by the tag)
    logic [165:0] w_c;
    always_comb begin
        int w;
        w = int'(tag8) + 4;
        w_c = '0;
        w_c[3:0] = tag8;
        for (int q = 0; q < 9; q++)
            for (int bb = 0; bb < 18; bb++)
                if (bb < w) w_c[4 + q * w + bb] = kb8[q][bb];
    end
    logic [9*18-1:0] k_flat;
    always_comb for (int q = 0; q < 9; q++) k_flat[q*18 +: 18] = kb8[q];

    // ======== optional output stages
    logic [165:0]    w_r [PIPE+1];
    logic [9*18-1:0] k_r [PIPE+1];
    logic            o_r [PIPE+1];
    assign w_r[0] = w_c;
    assign k_r[0] = k_flat;
    assign o_r[0] = ok8;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) begin
            w_r[s+1] <= w_r[s];
            k_r[s+1] <= k_r[s];
            o_r[s+1] <= o_r[s];
        end
    end
    assign word  = w_r[PIPE];
    assign out_k = k_r[PIPE];
    assign ok    = o_r[PIPE];
endmodule
