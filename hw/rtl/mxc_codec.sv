// Cell block with a scale per cell: one E8M0 scale and nine INT14 elements (OCP MX
// scale rule, X = floor(log2 max|v|) - emax_elem with emax_elem = 0 for
// INT14), nearest even, symmetric clamp to +-8191; bit-exact with
// mxq_encode_block / mxq_decode_block (mxq_int(14)). Inputs are the nine
// FP32 g = h / w; FP32 subnormals encode to 0. Baseline format of the hardware comparison.
module mxc_enc #(parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [9*32-1:0] in_f,
    output logic [7:0]      out_s,
    output logic [9*14-1:0] out_c
);
`include "lbmx_fp.svh"
    // stage A: largest exponent (latency 2 + PIPE)
    // largest exponent: all pairwise comparisons in parallel, then a one-hot
    // select (two levels instead of a chain or a tree of muxes)
    logic [7:0] emax_c;
    always_comb begin
        logic [7:0] e [9];
        logic win;
        for (int q = 0; q < 9; q++) e[q] = in_f[q*32+23 +: 8];
        emax_c = '0;
        for (int q = 0; q < 9; q++) begin
            win = 1'b1;
            for (int j = 0; j < 9; j++)
                if (j < q) win &= e[q] > e[j];
                else if (j > q) win &= e[q] >= e[j];
            if (win) emax_c |= e[q];
        end
    end
    logic [7:0] emax1;
    logic [9*32-1:0] f1;
    always_ff @(posedge clk) begin emax1 <= emax_c; f1 <= in_f; end
    // stage B: shift with guard and sticky
    logic [13:0] q_c [9];
    logic        g_c [9], s_c [9], z_c [9], sg_c [9];
    always_comb begin
        logic [25:0] qgs;
        for (int q = 0; q < 9; q++) begin
            qgs = rsh({1'b1, f1[q*32 +: 23]}, 10'd11 + 10'(emax1) - 10'(f1[q*32+23 +: 8]));
            q_c[q] = qgs[15:2];
            g_c[q] = qgs[1];
            s_c[q] = qgs[0];
            z_c[q] = (f1[q*32+23 +: 8] == 0);
            sg_c[q] = f1[q*32+31];
        end
    end
    logic [13:0] q2 [9];
    logic        g2 [9], s2 [9], z2 [9], sg2 [9];
    logic [7:0]  emax2;
    always_ff @(posedge clk) begin q2 <= q_c; g2 <= g_c; s2 <= s_c; z2 <= z_c; sg2 <= sg_c; emax2 <= emax1; end
    // stage C: nearest even, symmetric clamp, sign
    logic [9*14-1:0] c;
    always_comb begin
        logic [13:0] k;
        for (int q = 0; q < 9; q++) begin
            k = q2[q] + 14'(g2[q] & (s2[q] | q2[q][0]));
            if (k > 14'd8191) k = 14'd8191;
            if (z2[q] || k == 0) c[q*14 +: 14] = '0;
            else c[q*14 +: 14] = sg2[q] ? 14'(-k) : k;
        end
    end
    logic [7:0] sr [PIPE+1];
    logic [9*14-1:0] cr [PIPE+1];
    assign sr[0] = emax2;
    assign cr[0] = c;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) begin sr[s+1] <= sr[s]; cr[s+1] <= cr[s]; end
    end
    assign out_s = sr[PIPE];
    assign out_c = cr[PIPE];
endmodule

module mxc_dec #(parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [7:0]      in_s,
    input  logic [9*14-1:0] in_c,
    output logic [9*32-1:0] out_f
);
    logic [9*32-1:0] f;
    always_comb begin
        logic signed [13:0] k;
        logic [13:0] mag;
        logic [23:0] mant;
        int msb;
        for (int q = 0; q < 9; q++) begin
            k = in_c[q*14 +: 14];
            mag = k[13] ? 14'(-k) : 14'(k);
            msb = 0;
            for (int b = 0; b < 14; b++) if (mag[b]) msb = b;
            mant = 24'(mag) << (23 - msb);
            if (mag == 0) f[q*32 +: 32] = 32'h0;
            else          f[q*32 +: 32] = {k[13], 8'(int'(in_s) - 12 + msb), mant[22:0]};
        end
    end
    logic [9*32-1:0] r [PIPE+1];
    assign r[0] = f;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) r[s+1] <= r[s];
    end
    assign out_f = r[PIPE];
endmodule
