// The version of hw/rtl/lbmx_dec.sv this solver was validated with.
// Decoder of the CCS fixed-step cell block (hw/hw_ref.h).
// in: packed cell, LSB first: [3:0] tag = w - 4, then nine w-bit two's
// complement elements k_q. out: k_q sign-extended to 18 bits and the FP32
// values g_q = k_q * 2^-E (exact: |k| < 2^17 fits the 24-bit significand).
// Pipelined, one cell per cycle; latency 2 + PIPE cycles.
module lbmx_dec #(
    parameter int PIPE = 0
) (
    input  logic                clk,
    input  logic [165:0]        in_word,
    input  logic [5:0]          E,
    output logic [9*18-1:0]     out_k,
    output logic [9*32-1:0]     out_f
);
    logic [9*18-1:0] k_c;
    logic [9*32-1:0] f_c;

    // unpack: one candidate per width, selected by the tag
    always_comb begin
        int w;
        logic [17:0] v;
        w = int'(in_word[3:0]) + 4;
        for (int q = 0; q < 9; q++) begin
            v = '0;
            for (int b = 0; b < 18; b++)
                if (b < w) v[b] = in_word[4 + q * w + b];
                else       v[b] = in_word[4 + q * w + w - 1];   // sign extension
            k_c[q*18 +: 18] = v;
        end
    end

    logic [9*18-1:0] k1;
    logic [5:0]      E1;
    always_ff @(posedge clk) begin k1 <= k_c; E1 <= E; end

    // int18 -> FP32 with exponent offset -E: leading one, then shift
    logic [17:0] mag_c [9];
    logic [4:0]  msb_c [9];
    always_comb begin
        logic signed [17:0] k;
        for (int q = 0; q < 9; q++) begin
            k = k1[q*18 +: 18];
            mag_c[q] = k[17] ? 18'(-k) : 18'(k);
            msb_c[q] = '0;
            for (int b = 0; b < 18; b++) if (mag_c[q][b]) msb_c[q] = 5'(b);
        end
    end
    logic [17:0]     mag2 [9];
    logic [4:0]      msb2 [9];
    logic [9*18-1:0] k2;
    logic [5:0]      E2;
    always_ff @(posedge clk) begin mag2 <= mag_c; msb2 <= msb_c; k2 <= k1; E2 <= E1; end
    always_comb begin
        logic [23:0] mant;
        for (int q = 0; q < 9; q++) begin
            mant = 24'(mag2[q]) << (5'd23 - msb2[q]);
            if (mag2[q] == 0) f_c[q*32 +: 32] = 32'h0;
            else f_c[q*32 +: 32] = {k2[q*18+17], 8'(8'd127 + 8'(msb2[q]) - 8'(E2)), mant[22:0]};
        end
    end

    // output pipeline
    logic [9*18-1:0] k_r [PIPE+1];
    logic [9*32-1:0] f_r [PIPE+1];
    assign k_r[0] = k2;
    assign f_r[0] = f_c;
    for (genvar s = 0; s < PIPE; s++) begin : g_pipe
        always_ff @(posedge clk) begin
            k_r[s+1] <= k_r[s];
            f_r[s+1] <= f_r[s];
        end
    end
    assign out_k = k_r[PIPE];
    assign out_f = f_r[PIPE];
endmodule
