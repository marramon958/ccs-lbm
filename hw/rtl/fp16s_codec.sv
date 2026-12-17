// FP16S (FP16 with exponent bias 30, Lehmann et al.) <-> FP32, nine values
// per cell, bit-exact with mxq_encode1 / mxq_decode1 (MXQ_FP16S): nearest
// even, gradual underflow, saturation to the largest finite value, +0 for
// zero. FP32 subnormal inputs encode to 0. Baseline format of the hardware comparison.
module fp16s_enc #(parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [9*32-1:0] in_f,
    output logic [9*16-1:0] out_c
);
`include "lbmx_fp.svh"
    // stage A: exponent, shift with guard and sticky (latency 1 + PIPE)
    logic [10:0] q_c [9];
    logic        g_c [9], s_c [9], z_c [9], big_c [9], sg_c [9];
    logic signed [5:0] exc_c [9];
    always_comb begin
        logic [7:0] e;
        logic signed [9:0] ex, exc;
        logic [25:0] qgs;
        for (int q = 0; q < 9; q++) begin
            e = in_f[q*32+23 +: 8];
            ex = $signed({2'b0, e}) - 10'sd127;
            exc = (ex < -10'sd29) ? -10'sd29 : ex;
            qgs = rsh({1'b1, in_f[q*32 +: 23]}, 10'(10'sd13 + exc - ex));
            q_c[q] = qgs[12:2];
            g_c[q] = qgs[1];
            s_c[q] = qgs[0];
            z_c[q] = (e == 0);
            big_c[q] = ex > 10'sd1;
            exc_c[q] = 6'(exc);
            sg_c[q] = in_f[q*32+31];
        end
    end
    logic [10:0] q1 [9];
    logic        g1 [9], s1 [9], z1 [9], big1 [9], sg1 [9];
    logic signed [5:0] exc1 [9];
    always_ff @(posedge clk) begin
        q1 <= q_c; g1 <= g_c; s1 <= s_c; z1 <= z_c; big1 <= big_c; sg1 <= sg_c; exc1 <= exc_c;
    end
    // stage B: nearest even, carry, subnormal / normal field, saturation
    logic [9*16-1:0] c;
    always_comb begin
        logic [11:0] k;
        logic signed [6:0] fld;
        for (int q = 0; q < 9; q++) begin
            k = 12'(q1[q]) + 12'(g1[q] & (s1[q] | q1[q][0]));
            fld = 7'(exc1[q]) + 7'sd30;
            if (k == 12'd2048) begin k = 12'd1024; fld = fld + 7'sd1; end
            if (k < 12'd1024) fld = '0;
            if (z1[q] || k == 0) c[q*16 +: 16] = 16'h0;
            else if (big1[q] || fld > 7'sd30) c[q*16 +: 16] = {sg1[q], 5'd30, 10'h3FF};
            else c[q*16 +: 16] = {sg1[q], 5'(fld), 10'(fld != 0 ? k - 12'd1024 : k)};
        end
    end
    logic [9*16-1:0] r [PIPE+1];
    assign r[0] = c;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) r[s+1] <= r[s];
    end
    assign out_c = r[PIPE];
endmodule

module fp16s_dec #(parameter int PIPE = 0) (
    input  logic            clk,
    input  logic [9*16-1:0] in_c,
    output logic [9*32-1:0] out_f
);
    logic [9*32-1:0] f;
    always_comb begin
        logic [4:0] fld;
        logic [9:0] mn;
        int msb;
        logic [22:0] m32;
        for (int q = 0; q < 9; q++) begin
            fld = in_c[q*16+10 +: 5];
            mn = in_c[q*16 +: 10];
            msb = 0;
            for (int b = 0; b < 10; b++) if (mn[b]) msb = b;
            m32 = 23'(mn) << (23 - msb);               // drop the leading one
            if (fld == 5'd31)     f[q*32 +: 32] = {in_c[q*16+15], 8'hFF, (mn != 0) ? 23'h400000 : 23'h0};
            else if (fld != 0)    f[q*32 +: 32] = {in_c[q*16+15], 8'(int'(fld) + 97), mn, 13'h0};
            else if (mn != 0)     f[q*32 +: 32] = {in_c[q*16+15], 8'(msb + 88), m32};
            else                  f[q*32 +: 32] = {in_c[q*16+15], 31'h0};
        end
    end
    logic [9*32-1:0] r [PIPE+1];
    assign r[0] = f;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) r[s+1] <= r[s];
    end
    assign out_f = r[PIPE];
endmodule
